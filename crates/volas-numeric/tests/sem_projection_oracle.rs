//! Independent exact-rational oracle for AR-14 SEM rounding order.
//!
//! Compares the two historical baseline rounding orders (`std / sqrt(n)` vs
//! `sqrt(var / n)`) against an independent arbitrary-precision rational
//! midpoint-square oracle for `sqrt(M2 / ((n - ddof) * n))`, and locks the
//! unified `volas_numeric` certified readout across whole-sample, rolling,
//! and resumed paths to the oracle bit-for-bit.

use volas_numeric::moments::{try_dispersion, Dispersion, FixedVariance};
use volas_numeric::window::UnanchoredVariance;
use volas_numeric::SpillBudget;

/// Minimal independent unsigned big integer (base 2^32, little-endian limbs).
#[derive(Clone, Debug, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u32>,
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn from_u128(mut v: u128) -> Self {
        let mut limbs = Vec::new();
        while v != 0 {
            limbs.push(v as u32);
            v >>= 32;
        }
        Self { limbs }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn cmp_val(&self, other: &Self) -> std::cmp::Ordering {
        self.limbs.len().cmp(&other.limbs.len()).then_with(|| {
            for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
                let ord = a.cmp(&b);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            std::cmp::Ordering::Equal
        })
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u64;
        for i in 0..len {
            let a = *self.limbs.get(i).unwrap_or(&0) as u64;
            let b = *other.limbs.get(i).unwrap_or(&0) as u64;
            let sum = a + b + carry;
            out.push(sum as u32);
            carry = sum >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn sub(&self, other: &Self) -> Self {
        assert!(self.cmp_val(other) != std::cmp::Ordering::Less);
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i] as i64;
            let b = *other.limbs.get(i).unwrap_or(&0) as i64;
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        assert_eq!(borrow, 0);
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = (a as u64) * (b as u64) + (out[i + j] as u64) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + other.limbs.len()] = carry as u32;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 32;
        let bit_shift = bits % 32;
        let mut out = vec![0u32; word_shift + self.limbs.len() + usize::from(bit_shift != 0)];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u32;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> (32 - bit_shift);
            }
            if carry != 0 {
                out[word_shift + self.limbs.len()] = carry;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }
}

/// Signed big integer for exact centered sums.
#[derive(Clone, Debug)]
struct BigInt {
    neg: bool,
    mag: BigUint,
}

impl BigInt {
    fn zero() -> Self {
        Self { neg: false, mag: BigUint::zero() }
    }

    fn add(&self, other: &Self) -> Self {
        if self.neg == other.neg {
            let mag = self.mag.add(&other.mag);
            Self { neg: self.neg && !mag.is_zero(), mag }
        } else {
            match self.mag.cmp_val(&other.mag) {
                std::cmp::Ordering::Equal => Self::zero(),
                std::cmp::Ordering::Greater => {
                    Self { neg: self.neg, mag: self.mag.sub(&other.mag) }
                }
                std::cmp::Ordering::Less => {
                    Self { neg: other.neg, mag: other.mag.sub(&self.mag) }
                }
            }
        }
    }
}

/// Decompose a finite f64 into `(neg, mantissa, exponent)` where `x = (-1)^neg * mantissa * 2^exponent`.
fn decode_f64(x: f64) -> (bool, u64, i32) {
    assert!(x.is_finite());
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp_bits == 0 {
        (neg, frac, -1074)
    } else {
        (neg, (1u64 << 52) | frac, exp_bits - 1023 - 52)
    }
}

/// Compare exact `num * 2^exp / den` against `(y_num * 2^y_exp)^2` where `y = y_num * 2^y_exp >= 0`.
fn cmp_sem_sq_with_square(
    num: &BigUint,
    exp: i32,
    den: &BigUint,
    y_num: &BigUint,
    y_exp: i32,
) -> std::cmp::Ordering {
    // Compare num * 2^exp / den  vs  y_num^2 * 2^(2 * y_exp)
    // i.e. num * 2^(exp - 2*y_exp)  vs  den * y_num^2
    let rhs_base = den.mul(&y_num.mul(y_num));
    let delta = exp - 2 * y_exp;
    if delta >= 0 {
        num.shl(delta as usize).cmp_val(&rhs_base)
    } else {
        num.cmp_val(&rhs_base.shl((-delta) as usize))
    }
}

/// Independent exact nearest-even binary64 for `sqrt(M2 / ((n - ddof) * n))`.
fn oracle_sem(sample: &[f64], ddof: usize) -> f64 {
    let n = sample.len();
    if n <= ddof {
        return f64::NAN;
    }
    // Exact lattice exponent: smallest exponent among sample elements.
    let mut min_exp = i32::MAX;
    let mut parts = Vec::with_capacity(n);
    for &x in sample {
        let (neg, m, e) = decode_f64(x);
        if m != 0 {
            min_exp = min_exp.min(e);
        }
        parts.push((neg, m, e));
    }
    if min_exp == i32::MAX {
        return 0.0;
    }
    // sum = sum_i x_i * 2^(-min_exp), sum_sq = sum_i (x_i * 2^(-min_exp))^2.
    let mut sum = BigInt::zero();
    let mut sum_sq = BigUint::zero();
    for &(neg, m, e) in &parts {
        if m == 0 {
            continue;
        }
        let shifted = BigUint::from_u128(u128::from(m)).shl((e - min_exp) as usize);
        sum = sum.add(&BigInt { neg, mag: shifted.clone() });
        sum_sq = sum_sq.add(&shifted.mul(&shifted));
    }
    // Exact centered numerator: C = n * sum_sq - sum^2 >= 0, scaled by 2^(2 * min_exp).
    let n_big = BigUint::from_u128(n as u128);
    let centered = n_big.mul(&sum_sq).sub(&sum.mag.mul(&sum.mag));
    if centered.is_zero() {
        return 0.0;
    }
    // sem^2 = centered * 2^(2 * min_exp) / (n^2 * (n - ddof)).
    let den = BigUint::from_u128((n as u128) * (n as u128) * ((n - ddof) as u128));
    let exp = 2 * min_exp;

    // Binary search over all non-negative finite f64 bit patterns [0 ..= f64::MAX.to_bits()]
    // to find the largest f64 `lo` with `lo^2 <= sem^2`.
    let max_bits = f64::MAX.to_bits();
    // Check overflow past f64::MAX midpoint: (f64::MAX + 0.5 ulp)^2 = ((2^53 - 1/2) * 2^971)^2
    let overflow_mid_num = BigUint::from_u128((1u128 << 54) - 1);
    if cmp_sem_sq_with_square(&centered, exp, &den, &overflow_mid_num, 970)
        != std::cmp::Ordering::Less
    {
        return f64::INFINITY;
    }

    let mut lo = 0u64;
    let mut hi = max_bits;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let (_, ym, ye) = decode_f64(f64::from_bits(mid));
        let ord = cmp_sem_sq_with_square(&centered, exp, &den, &BigUint::from_u128(u128::from(ym)), ye);
        if ord != std::cmp::Ordering::Less {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == max_bits {
        return f64::from_bits(max_bits);
    }
    let lo_f = f64::from_bits(lo);
    let hi_f = f64::from_bits(lo + 1);
    let (_, lm, le) = decode_f64(lo_f);
    let (_, hm, he) = decode_f64(hi_f);
    // Exact midpoint = (lo_f + hi_f) / 2 on common exponent min(le, he) - 1.
    let common_e = le.min(he);
    let lo_scaled = BigUint::from_u128(u128::from(lm)).shl((le - common_e) as usize);
    let hi_scaled = BigUint::from_u128(u128::from(hm)).shl((he - common_e) as usize);
    let mid_num = lo_scaled.add(&hi_scaled);
    let mid_exp = common_e - 1;
    let _ = mid_num.bit_len();
    match cmp_sem_sq_with_square(&centered, exp, &den, &mid_num, mid_exp) {
        std::cmp::Ordering::Less => lo_f,
        std::cmp::Ordering::Greater => hi_f,
        std::cmp::Ordering::Equal => {
            if lo & 1 == 0 { lo_f } else { hi_f }
        }
    }
}

#[test]
fn sem_rounding_order() {
    let budget = SpillBudget::new(1 << 20);
    let mut cases: Vec<(&str, Vec<f64>, usize)> = vec![
        ("ar14_canonical_ddof1", vec![0.0, 1.0, 2.0], 1),
        ("ar14_canonical_ddof0", vec![0.0, 1.0, 2.0], 0),
        ("constant_zero_ddof1", vec![0.0, 0.0, 0.0], 1),
        ("constant_nonzero_ddof1", vec![42.0, 42.0, 42.0, 42.0], 1),
        ("constant_nonzero_ddof0", vec![42.0, 42.0, 42.0, 42.0], 0),
        ("five_point_ddof1", vec![0.0, 1.0, 2.0, 3.0, 4.0], 1),
        ("five_point_ddof0", vec![0.0, 1.0, 2.0, 3.0, 4.0], 0),
    ];

    // Power-of-two scales from subnormal through high finite range.
    let scales: &[i32] = &[-1074, -1050, -1022, -512, 0, 512, 1020, 1022];
    for &p in scales {
        let s = f64::from_bits(if p >= -1022 {
            ((p + 1023) as u64) << 52
        } else {
            1u64 << (p + 1074)
        });
        assert!(s.is_finite() && s > 0.0);
        cases.push(("scale_ddof1", vec![0.0, s, 2.0 * s], 1));
        cases.push(("scale_ddof0", vec![0.0, s, 2.0 * s], 0));
    }

    let mut baseline_std_div_sqrtn_diffs = 0usize;
    let mut baseline_sqrt_var_div_n_diffs = 0usize;

    for (label, sample, ddof) in &cases {
        let n = sample.len();
        let expected = oracle_sem(sample, *ddof);

        // Baseline rounding order A: std_f64 / (n as f64).sqrt()
        let var_f64 = try_dispersion(sample, *ddof, Dispersion::Variance, &budget).unwrap();
        let std_f64 = try_dispersion(sample, *ddof, Dispersion::StandardDeviation, &budget).unwrap();
        let baseline_a = std_f64 / (n as f64).sqrt();
        // Baseline rounding order B: (var_f64 / n as f64).sqrt()
        let baseline_b = (var_f64 / (n as f64)).sqrt();

        if baseline_a.to_bits() != expected.to_bits() {
            baseline_std_div_sqrtn_diffs += 1;
            eprintln!(
                "[AR-14 diff A std/sqrt(n)] {label} ddof={ddof} sample={sample:?}: \
                 baseline_a={:#018x} expected={:#018x}",
                baseline_a.to_bits(),
                expected.to_bits()
            );
        }
        if baseline_b.to_bits() != expected.to_bits() {
            baseline_sqrt_var_div_n_diffs += 1;
            eprintln!(
                "[AR-14 diff B sqrt(var/n)] {label} ddof={ddof} sample={sample:?}: \
                 baseline_b={:#018x} expected={:#018x}",
                baseline_b.to_bits(),
                expected.to_bits()
            );
        }

        // 1. Whole-sample certified path
        let whole = try_dispersion(sample, *ddof, Dispersion::StandardError, &budget).unwrap();
        assert_eq!(
            whole.to_bits(),
            expected.to_bits(),
            "whole-sample mismatch for {label} ddof={ddof} sample={sample:?}: got {whole:e} ({:#018x}), expected {expected:e} ({:#018x})",
            whole.to_bits(),
            expected.to_bits()
        );

        // 2. FixedVariance rolling path
        let mut fixed = FixedVariance::new();
        for &x in sample {
            fixed.update(x, true);
        }
        let fixed_out = fixed.readout(n).unwrap().project(*ddof, Dispersion::StandardError).unwrap();
        assert_eq!(
            fixed_out.to_bits(),
            expected.to_bits(),
            "FixedVariance mismatch for {label} ddof={ddof} sample={sample:?}"
        );

        // 3. Resumed FixedVariance path (encode -> decode -> readout)
        let mut encoded = [0u8; FixedVariance::ENCODED_LEN];
        assert!(fixed.encode(&mut encoded));
        let resumed = FixedVariance::decode(&encoded).unwrap();
        let resumed_out = resumed.readout(n).unwrap().project(*ddof, Dispersion::StandardError).unwrap();
        assert_eq!(
            resumed_out.to_bits(),
            expected.to_bits(),
            "resumed FixedVariance mismatch for {label} ddof={ddof} sample={sample:?}"
        );

        // 4. UnanchoredVariance rolling path
        let mut unanchored = UnanchoredVariance::with_budget(&budget);
        unanchored.try_advance(n - 1, n, n, &|i| sample[i]).unwrap();
        let unanchored_out = unanchored
            .try_certified()
            .unwrap()
            .unwrap()
            .project(*ddof, Dispersion::StandardError)
            .unwrap();
        assert_eq!(
            unanchored_out.to_bits(),
            expected.to_bits(),
            "UnanchoredVariance mismatch for {label} ddof={ddof} sample={sample:?}"
        );
    }

    eprintln!(
        "[AR-14 summary] cases={} baseline_std_div_sqrtn_diffs={} baseline_sqrt_var_div_n_diffs={}",
        cases.len(),
        baseline_std_div_sqrtn_diffs,
        baseline_sqrt_var_div_n_diffs
    );
    // Confirm the canonical [0.0, 1.0, 2.0] ddof=1 witness separates the two baseline orders.
    assert!(baseline_std_div_sqrtn_diffs > 0 || baseline_sqrt_var_div_n_diffs > 0);
}
