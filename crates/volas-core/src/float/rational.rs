//! Exact arbitrary-precision binary-scaled rational arithmetic for quotient-sum recovery.
//!
//! Every finite binary float is `±m · 2^e` with an odd integer `m`. Keeping the
//! power of two separate from the odd denominator keeps exact sums and centred
//! moments compact even across extreme float64 exponent spans, and rounds once
//! to IEEE-754 `f64` (round-to-nearest-even) at the end.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::{Wide, WideSum};

/// Canonical little-endian unsigned big integer (no trailing zero limbs; zero is empty).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BigUint(Vec<u64>);

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .len()
            .cmp(&other.0.len())
            .then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}

impl BigUint {
    pub(super) fn from_u64(v: u64) -> Self {
        if v == 0 { Self::default() } else { Self(vec![v]) }
    }

    pub(super) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }

    fn bit_len(&self) -> usize {
        self.0
            .last()
            .map_or(0, |&top| (self.0.len() - 1) * 64 + (64 - top.leading_zeros() as usize))
    }

    fn trailing_zeros(&self) -> usize {
        let idx = self.0.iter().position(|&w| w != 0).unwrap();
        idx * 64 + self.0[idx].trailing_zeros() as usize
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.0.len().max(other.0.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u128;
        for i in 0..len {
            let a = u128::from(self.0.get(i).copied().unwrap_or(0));
            let b = u128::from(other.0.get(i).copied().unwrap_or(0));
            let sum = a + b + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        Self(out)
    }

    fn sub_ge(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.0.len());
        let mut borrow = 0u128;
        for i in 0..self.0.len() {
            let a = u128::from(self.0[i]);
            let b = u128::from(other.0.get(i).copied().unwrap_or(0)) + borrow;
            let (diff, next) = if a >= b { (a - b, 0) } else { ((1u128 << 64) + a - b, 1) };
            out.push(diff as u64);
            borrow = next;
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::default();
        }
        let mut out = vec![0u64; self.0.len() + other.0.len()];
        for (i, &a) in self.0.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in other.0.iter().enumerate() {
                let prod = u128::from(a) * u128::from(b) + u128::from(out[i + j]) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            out[i + other.0.len()] = carry as u64;
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    fn mul_u64(&self, k: u64) -> Self {
        if self.is_zero() || k == 0 {
            return Self::default();
        }
        let mut out = Vec::with_capacity(self.0.len() + 1);
        let mut carry = 0u128;
        for &a in &self.0 {
            let prod = u128::from(a) * u128::from(k) + carry;
            out.push(prod as u64);
            carry = prod >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        Self(out)
    }

    fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let words = bits / 64;
        let shift = bits % 64;
        let mut out = vec![0u64; words + self.0.len() + usize::from(shift != 0)];
        if shift == 0 {
            out[words..words + self.0.len()].copy_from_slice(&self.0);
        } else {
            let mut carry = 0u64;
            for (i, &a) in self.0.iter().enumerate() {
                out[words + i] = (a << shift) | carry;
                carry = a >> (64 - shift);
            }
            out[words + self.0.len()] = carry;
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    fn shr(&self, bits: usize) -> Self {
        let words = bits / 64;
        let shift = bits % 64;
        let slice = &self.0[words..];
        let mut out = Vec::with_capacity(slice.len());
        if shift == 0 {
            out.extend_from_slice(slice);
        } else {
            for i in 0..slice.len() {
                let lo = slice[i] >> shift;
                let hi = slice.get(i + 1).copied().unwrap_or(0) << (64 - shift);
                out.push(lo | hi);
            }
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    fn shr_to_u128(&self, shift: usize) -> u128 {
        let w = shift / 64;
        let b = shift % 64;
        let limb = |i: usize| u128::from(self.0.get(i).copied().unwrap_or(0));
        if b == 0 {
            limb(w) | (limb(w + 1) << 64)
        } else {
            (limb(w) >> b) | (limb(w + 1) << (64 - b)) | (limb(w + 2) << (128 - b))
        }
    }
}

/// Signed big integer; zero always has `neg == false`.
#[derive(Clone, Debug, Default)]
pub(super) struct BigInt {
    pub(super) neg: bool,
    pub(super) mag: BigUint,
}

impl BigInt {
    pub(super) fn zero() -> Self {
        Self::default()
    }

    fn from_signed_u64(neg: bool, mag: u64) -> Self {
        let mag = BigUint::from_u64(mag);
        Self { neg: neg && !mag.is_zero(), mag }
    }

    pub(super) fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }

    pub(super) fn negate(mut self) -> Self {
        if !self.is_zero() {
            self.neg = !self.neg;
        }
        self
    }

    pub(super) fn add(&self, other: &Self) -> Self {
        if self.neg == other.neg {
            let mag = self.mag.add(&other.mag);
            Self { neg: self.neg && !mag.is_zero(), mag }
        } else {
            match self.mag.cmp(&other.mag) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self { neg: self.neg, mag: self.mag.sub_ge(&other.mag) },
                Ordering::Less => Self { neg: other.neg, mag: other.mag.sub_ge(&self.mag) },
            }
        }
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.clone().negate())
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        let mag = self.mag.mul(&other.mag);
        Self { neg: (self.neg ^ other.neg) && !mag.is_zero(), mag }
    }

    pub(super) fn mul_uint(&self, other: &BigUint) -> Self {
        let mag = self.mag.mul(other);
        Self { neg: self.neg && !mag.is_zero(), mag }
    }

    fn mul_u64(&self, k: u64) -> Self {
        let mag = self.mag.mul_u64(k);
        Self { neg: self.neg && !mag.is_zero(), mag }
    }

    pub(super) fn shl(&self, bits: usize) -> Self {
        Self { neg: self.neg, mag: self.mag.shl(bits) }
    }

    pub(super) fn strip_twos(&mut self) -> i64 {
        if self.is_zero() {
            return 0;
        }
        let tz = self.mag.trailing_zeros();
        if tz > 0 {
            self.mag = self.mag.shr(tz);
        }
        tz as i64
    }
}

/// Exact rational term `(num / den) · 2^exp` with `den > 0` odd.
pub(super) type Rational = (BigInt, BigUint, i64);

/// Convert a finite `Wide` into an exact odd dyadic `(mantissa, exp)` with `value = mantissa · 2^exp`.
pub(super) fn wide_to_dyadic(w: Wide) -> (BigInt, i64) {
    let (sig, power) = w.parts();
    if sig == 0.0 {
        return (BigInt::zero(), 0);
    }
    let bits = sig.to_bits();
    let neg = (bits >> 63) != 0;
    let mant = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
    let tz = mant.trailing_zeros();
    (BigInt::from_signed_u64(neg, mant >> tz), power - 52 + i64::from(tz))
}

/// Convert a finite `WideSum` into an exact odd dyadic `(mantissa, exp)`.
pub(super) fn wide_sum_to_dyadic(ws: &WideSum) -> (BigInt, i64) {
    let words: Vec<_> = ws
        .words_slice()
        .iter()
        .copied()
        .filter(|w| !w.is_zero())
        .map(wide_to_dyadic)
        .collect();
    if words.is_empty() {
        return (BigInt::zero(), 0);
    }
    let min_exp = words.iter().map(|&(_, e)| e).min().unwrap();
    let mut total = BigInt::zero();
    for (m, e) in words {
        total = total.add(&m.shl((e - min_exp) as usize));
    }
    let shift = total.strip_twos();
    (total, min_exp + shift)
}

/// Prefix-suffix products: `cofactors[i] = Π_{j != i} dens[j]`, `common = Π dens[j]`.
fn common_denominator(dens: &[&BigUint]) -> (Vec<BigUint>, BigUint) {
    let m = dens.len();
    let one = BigUint::from_u64(1);
    let mut prefix = Vec::with_capacity(m + 1);
    prefix.push(one.clone());
    for d in dens {
        prefix.push(prefix.last().unwrap().mul(d));
    }
    let common = prefix.pop().unwrap();
    let mut suffix = one;
    let mut cofactors = vec![BigUint::default(); m];
    for i in (0..m).rev() {
        cofactors[i] = prefix[i].mul(&suffix);
        suffix = suffix.mul(dens[i]);
    }
    (cofactors, common)
}

/// Sum exact rationals `(n_k / d_k) · 2^e_k` (`d_k` odd and positive) into one exact rational.
pub(super) fn sum_rationals(terms: &[Rational]) -> Rational {
    let mut by_den: BTreeMap<&BigUint, Vec<(&BigInt, i64)>> = BTreeMap::new();
    for (n, d, e) in terms {
        if !n.is_zero() {
            by_den.entry(d).or_default().push((n, *e));
        }
    }
    let mut groups: Vec<(&BigUint, BigInt, i64)> = Vec::with_capacity(by_den.len());
    for (d, items) in by_den {
        let min_e = items.iter().map(|&(_, e)| e).min().unwrap();
        let mut sum = BigInt::zero();
        for (n, e) in items {
            sum = sum.add(&n.shl((e - min_e) as usize));
        }
        let shift = sum.strip_twos();
        if !sum.is_zero() {
            groups.push((d, sum, min_e + shift));
        }
    }
    if groups.is_empty() {
        return (BigInt::zero(), BigUint::from_u64(1), 0);
    }
    let dens: Vec<&BigUint> = groups.iter().map(|&(d, _, _)| d).collect();
    let (cofactors, common) = common_denominator(&dens);
    let min_e = groups.iter().map(|&(_, _, e)| e).min().unwrap();
    let mut total = BigInt::zero();
    for ((_, n, e), cof) in groups.into_iter().zip(&cofactors) {
        total = total.add(&n.mul_uint(cof).shl((e - min_e) as usize));
    }
    let shift = total.strip_twos();
    (total, common, min_e + shift)
}

/// Clear all distinct odd denominators of `series`, returning `(u, D, e_min)` such that
/// `series[i] == (u[i] / D) · 2^e_min`.
fn clear_denominators(series: &[Rational]) -> (Vec<BigInt>, BigUint, i64) {
    let mut index: BTreeMap<&BigUint, usize> = BTreeMap::new();
    let mut dens: Vec<&BigUint> = Vec::new();
    for (n, d, _) in series {
        if !n.is_zero() && !index.contains_key(d) {
            index.insert(d, dens.len());
            dens.push(d);
        }
    }
    if dens.is_empty() {
        return (vec![BigInt::zero(); series.len()], BigUint::from_u64(1), 0);
    }
    let (cofactors, common) = common_denominator(&dens);
    let min_e = series
        .iter()
        .filter(|(n, _, _)| !n.is_zero())
        .map(|&(_, _, e)| e)
        .min()
        .unwrap();
    let ints = series
        .iter()
        .map(|(n, d, e)| {
            if n.is_zero() {
                BigInt::zero()
            } else {
                n.mul_uint(&cofactors[index[d]]).shl((e - min_e) as usize)
            }
        })
        .collect();
    (ints, common, min_e)
}

/// Exact rational `(p·Σ(x_i·y_i) − Σx_i·Σy_i) / (p·Σ(x_i²) − (Σx_i)²)` rounded once to `f64`,
/// or `0.0` when the exact variance is zero.
pub(super) fn centered_ratio_exact(xs: &[Rational], ys: &[Rational]) -> f64 {
    let p = xs.len() as u64;
    let (ux, dx, ex) = clear_denominators(xs);
    let mut sum_x = BigInt::zero();
    let mut sum_xx = BigInt::zero();
    for x in &ux {
        sum_x = sum_x.add(x);
        sum_xx = sum_xx.add(&x.mul(x));
    }
    let var_int = sum_xx.mul_u64(p).sub(&sum_x.mul(&sum_x));
    if var_int.is_zero() {
        return 0.0;
    }
    let (uy, dy, ey) = clear_denominators(ys);
    let mut sum_y = BigInt::zero();
    let mut sum_xy = BigInt::zero();
    for (x, y) in ux.iter().zip(&uy) {
        sum_y = sum_y.add(y);
        sum_xy = sum_xy.add(&x.mul(y));
    }
    let cross_int = sum_xy.mul_u64(p).sub(&sum_x.mul(&sum_y));
    let num = cross_int.mul_uint(&dx);
    let den = var_int.mag.mul(&dy);
    round_rational_to_f64(&num, &den, ey - ex)
}

/// Exact IEEE-754 round-to-nearest-even of `(num / den) · 2^exp`, with `den > 0`.
pub(super) fn round_rational_to_f64(num: &BigInt, den: &BigUint, exp: i64) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    let a = &num.mag;
    let b = den;
    let neg = num.neg;
    let diff = a.bit_len() as i64 - b.bit_len() as i64;
    let ge = if diff >= 0 {
        a.cmp(&b.shl(diff as usize)) != Ordering::Less
    } else {
        a.shl((-diff) as usize).cmp(b) != Ordering::Less
    };
    let mut k = exp + diff - i64::from(!ge);
    if k > 1023 {
        return if neg { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    if k < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }
    let u = (k - 52).max(-1074);
    let s = exp - u;
    let (num_scaled, den_scaled) = if s >= 0 {
        (a.shl(s as usize), b.clone())
    } else {
        (a.clone(), b.shl((-s) as usize))
    };
    let shift = den_scaled.bit_len().saturating_sub(64);
    let d_top = den_scaled.shr_to_u128(shift);
    let n_top = num_scaled.shr_to_u128(shift);
    let mut q = (n_top / d_top) as u64;
    let mut prod = den_scaled.mul_u64(q);
    if prod > num_scaled {
        q -= 1;
        prod = prod.sub_ge(&den_scaled);
    }
    let rem = num_scaled.sub_ge(&prod);
    debug_assert!(rem < den_scaled);
    let round_up = match rem.shl(1).cmp(&den_scaled) {
        Ordering::Less => false,
        Ordering::Greater => true,
        Ordering::Equal => (q & 1) != 0,
    };
    if round_up {
        q += 1;
    }
    let mut bits = if k < -1022 {
        q
    } else {
        if q == (1u64 << 53) {
            q >>= 1;
            k += 1;
        }
        if k > 1023 {
            f64::INFINITY.to_bits()
        } else {
            (((k + 1023) as u64) << 52) | (q & ((1u64 << 52) - 1))
        }
    };
    if neg {
        bits |= 1u64 << 63;
    }
    f64::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_rounding_matches_ieee_boundaries_and_multi_limb_edges() {
        let u = f64::from_bits(1);
        let big_u = BigUint::from_u64;
        let big_i = |neg: bool, v: u64| BigInt::from_signed_u64(neg, v);

        // BigUint / BigInt edge operations (zeros, carries, word-aligned shifts)
        assert_eq!(big_u(0).bit_len(), 0);
        assert!(big_u(0).mul(&big_u(5)).is_zero());
        assert!(big_u(5).mul_u64(0).is_zero());
        assert_eq!(big_u(u64::MAX).mul_u64(2), big_u(1).shl(65).sub_ge(&big_u(2)));
        assert_eq!(big_u(u64::MAX).add(&big_u(1)), big_u(1).shl(64));
        assert_eq!(big_u(1).shl(64).shr(64), big_u(1));
        assert_eq!(big_u(3).shl(128).shr(128), big_u(3));
        assert_eq!(big_u(1).shl(64).sub_ge(&big_u(1)), big_u(u64::MAX));
        assert!(big_i(false, 5).add(&big_i(true, 5)).is_zero());
        assert!(big_i(false, 2).add(&big_i(true, 5)).neg);
        assert!(!big_i(false, 5).add(&big_i(true, 2)).neg);
        assert!(big_i(false, 0).negate().is_zero());
        let mut z = BigInt::zero();
        assert_eq!(z.strip_twos(), 0);
        assert!(sum_rationals(&[]).0.is_zero());
        assert_eq!(wide_sum_to_dyadic(&WideSum::default()).1, 0);
        assert_eq!(wide_to_dyadic(Wide::of(0.0)).1, 0);
        let mut cancel_ws = WideSum::default();
        cancel_ws.add(Wide::new(1.0, 100));
        cancel_ws.add(Wide::new(-1.0, 100));
        assert!(wide_sum_to_dyadic(&cancel_ws).0.is_zero());

        // Zero, overflow, and deep underflow (including -0.0)
        assert_eq!(round_rational_to_f64(&big_i(false, 0), &big_u(3), 0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(1), 1024), f64::INFINITY);
        assert_eq!(round_rational_to_f64(&big_i(true, 1), &big_u(1), 1024), f64::NEG_INFINITY);
        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(1), -1076).to_bits(), 0.0_f64.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(true, 1), &big_u(1), -1076).to_bits(), (-0.0_f64).to_bits());

        // Subnormal half-to-even ties and carry into MIN_POSITIVE
        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(1), -1075).to_bits(), 0.0_f64.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(false, 3), &big_u(2), -1075).to_bits(), u.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(false, 3), &big_u(1), -1075).to_bits(), (2.0 * u).to_bits());
        let max_sub_half = (1u64 << 53) - 1;
        assert_eq!(
            round_rational_to_f64(&big_i(false, max_sub_half), &big_u(1), -1075).to_bits(),
            f64::MIN_POSITIVE.to_bits()
        );

        // Normal ties, power-of-two carry, and MAX -> INF overflow tie
        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 53) + 1), &big_u(1), -53), 1.0);
        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 53) + 3), &big_u(1), -53), 1.0_f64.next_up().next_up());
        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 54) - 1), &big_u(1), -53), 2.0);
        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 54) - 1), &big_u(1), 970), f64::INFINITY);
        assert_eq!(round_rational_to_f64(&big_i(true, (1u64 << 54) - 1), &big_u(1), 970), f64::NEG_INFINITY);

        // Multi-limb denominator where top-64 estimate overestimates q by 1 (prod > num_scaled)
        let den = big_u(1).shl(65).add(&big_u(1));
        let num = BigInt { neg: false, mag: big_u(1).shl(117) };
        assert_eq!(round_rational_to_f64(&num, &den, -52), 1.0);
        // Word-aligned shift (shift % 64 == 0)
        let den_word = big_u(1).shl(128).add(&big_u(1));
        let num_word = BigInt { neg: false, mag: big_u(1).shl(128) };
        assert_eq!(round_rational_to_f64(&num_word, &den_word, 0), 1.0);
        // diff < 0 branch (a.bit_len() < b.bit_len())
        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(3), 0), 1.0 / 3.0);
    }
}
