//! Exact arbitrary-precision binary-scaled rational arithmetic for quotient-sum recovery.
//!
//! Every finite binary float is `±m · 2^e` with an odd integer `m`. Keeping the
//! power of two separate from the odd denominator keeps exact sums and centred
//! moments compact even across extreme float64 exponent spans, and rounds once
//! to IEEE-754 `f64` (round-to-nearest-even) at the end.

use std::cmp::Ordering;
use std::collections::BTreeMap;

pub(super) use num_bigint::{BigInt, BigUint, Sign};

use crate::wide::{Wide, WideSum};

/// Exact rational term `(num / den) · 2^exp` with `den > 0` odd.
pub(crate) type Rational = (BigInt, BigUint, i64);

#[inline]
fn mul_uint(a: &BigUint, b: &BigUint) -> BigUint {
    #[cfg(test)]
    tests::record_mul(a.bits(), b.bits());
    a * b
}

#[inline]
fn mul_uint_u64(a: &BigUint, k: u64) -> BigUint {
    #[cfg(test)]
    tests::record_mul(a.bits(), u64::from(64 - k.leading_zeros()));
    a * k
}

#[inline]
fn mul_int(a: &BigInt, b: &BigInt) -> BigInt {
    #[cfg(test)]
    tests::record_mul(a.bits(), b.bits());
    a * b
}

#[inline]
fn mul_int_u64(a: &BigInt, k: u64) -> BigInt {
    #[cfg(test)]
    tests::record_mul(a.bits(), u64::from(64 - k.leading_zeros()));
    BigInt::from_biguint(a.sign(), a.magnitude() * k)
}

#[inline]
pub(super) fn mul_int_uint(a: &BigInt, b: &BigUint) -> BigInt {
    #[cfg(test)]
    tests::record_mul(a.bits(), b.bits());
    BigInt::from_biguint(a.sign(), a.magnitude() * b)
}

fn strip_twos(n: &mut BigInt) -> i64 {
    let Some(tz) = n.trailing_zeros() else {
        return 0;
    };
    if tz > 0 {
        *n >>= tz;
    }
    tz as i64
}

pub(super) fn combine_shifted(a: BigInt, ea: i64, b: BigInt, eb: i64) -> (BigInt, i64) {
    if a.sign() == Sign::NoSign {
        return (b, eb);
    }
    if b.sign() == Sign::NoSign {
        return (a, ea);
    }
    let min_e = ea.min(eb);
    let mut sum = (a << ((ea - min_e) as usize)) + (b << ((eb - min_e) as usize));
    let shift = strip_twos(&mut sum);
    (sum, min_e + shift)
}

/// Convert a finite `Wide` into an exact odd dyadic `(mantissa, exp)` with `value = mantissa · 2^exp`.
pub(super) fn wide_to_dyadic(w: Wide) -> (BigInt, i64) {
    let (sig, power) = w.parts();
    if sig == 0.0 {
        return (BigInt::ZERO, 0);
    }
    let bits = sig.to_bits();
    let sign = if (bits >> 63) != 0 { Sign::Minus } else { Sign::Plus };
    let mant = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
    let tz = mant.trailing_zeros();
    (BigInt::from_biguint(sign, BigUint::from(mant >> tz)), power - 52 + i64::from(tz))
}

/// Convert a finite `WideSum` into an exact odd dyadic `(mantissa, exp)`.
pub(crate) fn wide_sum_to_dyadic(ws: &WideSum) -> (BigInt, i64) {
    let words: Vec<_> = ws
        .words_slice()
        .iter()
        .copied()
        .filter(|w| !w.is_zero())
        .map(wide_to_dyadic)
        .collect();
    if words.is_empty() {
        return (BigInt::ZERO, 0);
    }
    let min_exp = words.iter().map(|&(_, e)| e).min().unwrap();
    let mut total = BigInt::ZERO;
    for (m, e) in words {
        total += m << ((e - min_exp) as usize);
    }
    let shift = strip_twos(&mut total);
    (total, min_exp + shift)
}

fn reduce_tree<T>(mut items: Vec<T>, mut merge: impl FnMut(T, T) -> T) -> T {
    while items.len() > 1 {
        let mut next = Vec::with_capacity(items.len().div_ceil(2));
        let mut iter = items.into_iter();
        while let Some(left) = iter.next() {
            next.push(match iter.next() {
                Some(right) => merge(left, right),
                None => left,
            });
        }
        items = next;
    }
    items.pop().unwrap()
}

fn merge_rational((na, da, ea): Rational, (nb, db, eb): Rational) -> Rational {
    let left = mul_int_uint(&na, &db);
    let right = mul_int_uint(&nb, &da);
    let (num, exp) = combine_shifted(left, ea, right, eb);
    if num.sign() == Sign::NoSign {
        return (BigInt::ZERO, BigUint::from(1u64), 0);
    }
    (num, mul_uint(&da, &db), exp)
}

/// Exact removable totals with one shared denominator. Each distinct row
/// denominator contributes one factor, which is divided out after its last
/// row leaves. Integer word work depends on the retained denominators.
#[derive(Debug)]
pub(crate) struct RollingRationals<const K: usize> {
    numerators: [(BigInt, i64); K],
    denominator: BigUint,
    factors: BTreeMap<BigUint, usize>,
}

impl<const K: usize> Default for RollingRationals<K> {
    fn default() -> Self {
        Self {
            numerators: std::array::from_fn(|_| (BigInt::ZERO, 0)),
            denominator: BigUint::from(1u64),
            factors: BTreeMap::new(),
        }
    }
}

impl<const K: usize> RollingRationals<K> {
    pub(crate) fn add(&mut self, (num, den, exp): &Rational, weights: [i64; K]) {
        if num.sign() == Sign::NoSign {
            return;
        }
        let count = self.factors.entry(den.clone()).or_default();
        if *count == 0 {
            self.denominator *= den;
            for (value, _) in &mut self.numerators {
                *value = mul_int_uint(value, den);
            }
        }
        *count += 1;
        self.accumulate(num, den, *exp, weights);
    }

    pub(crate) fn remove(&mut self, (num, den, exp): &Rational, weights: [i64; K]) {
        if num.sign() == Sign::NoSign {
            return;
        }
        self.accumulate(num, den, *exp, weights.map(|w| -w));
        let count = self.factors.get_mut(den).unwrap();
        *count -= 1;
        if *count == 0 {
            self.factors.remove(den);
            self.denominator /= den;
            for (value, _) in &mut self.numerators {
                *value = BigInt::from_biguint(value.sign(), value.magnitude() / den);
            }
        }
    }

    fn accumulate(&mut self, num: &BigInt, den: &BigUint, exp: i64, weights: [i64; K]) {
        let scaled = mul_int_uint(num, &(&self.denominator / den));
        for ((value, power), weight) in self.numerators.iter_mut().zip(weights) {
            (*value, *power) = combine_shifted(std::mem::take(value), *power, &scaled * weight, exp);
        }
    }

    pub(crate) fn subtract_channel(&mut self, from: usize, channel: usize) {
        let (value, exp) = &self.numerators[channel];
        let (term, term_exp) = (-value, *exp);
        let (value, exp) = &mut self.numerators[from];
        (*value, *exp) = combine_shifted(std::mem::take(value), *exp, term, term_exp);
    }

    pub(crate) fn value(&self, channel: usize) -> Rational {
        let (value, exp) = &self.numerators[channel];
        (value.clone(), self.denominator.clone(), *exp)
    }
}

pub(crate) fn rational_product((a, da, ea): &Rational, (b, db, eb): &Rational) -> Rational {
    (mul_int(a, b), mul_uint(da, db), ea + eb)
}

pub(crate) fn rational_comoment(
    mut product_sum: Rational, left: &Rational, right: &Rational, count: usize,
) -> Rational {
    product_sum.0 *= count;
    let (cross, den, exp) = rational_product(left, right);
    merge_rational(product_sum, (-cross, den, exp))
}

pub(crate) fn rational_ratio(
    (num, num_den, num_exp): Rational, (div, div_den, div_exp): Rational,
) -> f64 {
    if div.sign() == Sign::NoSign {
        return match num.sign() {
            Sign::Minus => f64::NEG_INFINITY,
            Sign::NoSign => f64::NAN,
            Sign::Plus => f64::INFINITY,
        };
    }
    let result = round_rational_to_f64(
        &mul_int_uint(&num, &div_den), &mul_uint(&num_den, div.magnitude()), num_exp - div_exp,
    );
    if div.sign() == Sign::Minus { -result } else { result }
}

/// Sum exact rationals `(n_k / d_k) · 2^e_k` (`d_k` odd and positive) into one exact rational.
pub(super) fn sum_rationals(terms: &[Rational]) -> Rational {
    let mut by_den: BTreeMap<&BigUint, Vec<(&BigInt, i64)>> = BTreeMap::new();
    for (n, d, e) in terms {
        if n.sign() != Sign::NoSign {
            by_den.entry(d).or_default().push((n, *e));
        }
    }
    let mut groups: Vec<Rational> = Vec::with_capacity(by_den.len());
    for (d, items) in by_den {
        let min_e = items.iter().map(|&(_, e)| e).min().unwrap();
        let mut sum = BigInt::ZERO;
        for (n, e) in items {
            sum += n << ((e - min_e) as usize);
        }
        let shift = strip_twos(&mut sum);
        if sum.sign() != Sign::NoSign {
            groups.push((sum, d.clone(), min_e + shift));
        }
    }
    if groups.is_empty() {
        return (BigInt::ZERO, BigUint::from(1u64), 0);
    }
    groups.sort_unstable_by_key(|&(_, _, e)| e);
    reduce_tree(groups, merge_rational)
}

/// First and second moments over a shared odd denominator `den`:
/// `Σx = (sum / den) · 2^exp_sum`, `Σx² = (sum_sq / den²) · 2^exp_sq`.
struct MomentNode {
    sum: BigInt,
    exp_sum: i64,
    sum_sq: BigInt,
    exp_sq: i64,
    den: BigUint,
    den_sq: BigUint,
}

fn merge_moments(a: MomentNode, b: MomentNode) -> MomentNode {
    let (sum, exp_sum) = combine_shifted(
        mul_int_uint(&a.sum, &b.den),
        a.exp_sum,
        mul_int_uint(&b.sum, &a.den),
        b.exp_sum,
    );
    let (sum_sq, exp_sq) = combine_shifted(
        mul_int_uint(&a.sum_sq, &b.den_sq),
        a.exp_sq,
        mul_int_uint(&b.sum_sq, &a.den_sq),
        b.exp_sq,
    );
    let den = mul_uint(&a.den, &b.den);
    let den_sq = mul_uint(&a.den_sq, &b.den_sq);
    MomentNode { sum, exp_sum, sum_sq, exp_sq, den, den_sq }
}

fn sum_first_and_second_moments(xs: &[Rational]) -> Option<MomentNode> {
    let mut by_den: BTreeMap<&BigUint, Vec<(&BigInt, i64)>> = BTreeMap::new();
    for (n, d, e) in xs {
        if n.sign() != Sign::NoSign {
            by_den.entry(d).or_default().push((n, *e));
        }
    }
    if by_den.is_empty() {
        return None;
    }
    let mut groups: Vec<MomentNode> = Vec::with_capacity(by_den.len());
    for (d, items) in by_den {
        let min_e = items.iter().map(|&(_, e)| e).min().unwrap();
        let mut sum = BigInt::ZERO;
        let mut sum_sq = BigInt::ZERO;
        for (n, e) in items {
            let shift = (e - min_e) as usize;
            sum += n << shift;
            sum_sq += mul_int(n, n) << (2 * shift);
        }
        let s1 = strip_twos(&mut sum);
        let s2 = strip_twos(&mut sum_sq);
        let den = d.clone();
        let den_sq = mul_uint(&den, &den);
        groups.push(MomentNode {
            sum,
            exp_sum: min_e + s1,
            sum_sq,
            exp_sq: 2 * min_e + s2,
            den,
            den_sq,
        });
    }
    groups.sort_unstable_by_key(|g| g.exp_sq);
    Some(reduce_tree(groups, merge_moments))
}

/// Exact rational `(p·Σ(x_i·y_i) − Σx_i·Σy_i) / (p·Σ(x_i²) − (Σx_i)²)` rounded once to `f64`,
/// or `0.0` when the exact variance is zero.
pub(super) fn centered_ratio_exact(xs: &[Rational], ys: &[Rational]) -> f64 {
    let p = xs.len() as u64;
    let Some(mx) = sum_first_and_second_moments(xs) else {
        return 0.0;
    };
    let p_sum_xx = mul_int_u64(&mx.sum_sq, p);
    let sum_x_sq = mul_int(&mx.sum, &mx.sum);
    let (var_num, ev) = combine_shifted(p_sum_xx, mx.exp_sq, -sum_x_sq, 2 * mx.exp_sum);
    if var_num.sign() == Sign::NoSign {
        return 0.0;
    }
    let (ny, dy, ey) = sum_rationals(ys);
    let xys: Vec<Rational> = xs
        .iter()
        .zip(ys)
        .filter_map(|((nx, dx, ex), (ny, dy, ey))| {
            if nx.sign() == Sign::NoSign || ny.sign() == Sign::NoSign {
                return None;
            }
            Some((mul_int(nx, ny), mul_uint(dx, dy), ex + ey))
        })
        .collect();
    let (nxy, dxy, exy) = sum_rationals(&xys);
    let dx_dy = mul_uint(&mx.den, &dy);
    let left = mul_int_uint(&mul_int_u64(&nxy, p), &dx_dy);
    let right = -mul_int_uint(&mul_int(&mx.sum, &ny), &dxy);
    let (cross_num, ec) = combine_shifted(left, exy, right, mx.exp_sum + ey);
    let num = mul_int_uint(&cross_num, &mx.den);
    let den = mul_uint(var_num.magnitude(), &mul_uint(&dxy, &dy));
    round_rational_to_f64(&num, &den, ec - ev)
}

/// Fill `out` (`gap - 1` interior slots between `a` and `b`, where
/// `gap = out.len() + 1`) with the exact linear interpolation
/// `((gap - t) * a + t * b) / gap` rounded once to IEEE-754 `f64`
/// (round-to-nearest-even). Non-finite endpoints follow pandas/IEEE
/// endpoint blending (`a + b`).
pub fn interpolate_linear_gap(a: f64, b: f64, out: &mut [f64]) {
    if out.is_empty() {
        return;
    }
    if !a.is_finite() || !b.is_finite() {
        out.fill(a + b);
        return;
    }
    if a == b {
        out.fill(a + 0.0);
        return;
    }
    let gap = (out.len() + 1) as u64;
    let tz = gap.trailing_zeros();
    let odd_gap = BigUint::from(gap >> tz);
    let (ma, ea) = wide_to_dyadic(Wide::of(a));
    let (mb, eb) = wide_to_dyadic(Wide::of(b));
    let (base_a, base_b, min_e) = if ma.sign() == Sign::NoSign {
        (BigInt::ZERO, mb, eb)
    } else if mb.sign() == Sign::NoSign {
        (ma, BigInt::ZERO, ea)
    } else {
        let min_e = ea.min(eb);
        (ma << ((ea - min_e) as usize), mb << ((eb - min_e) as usize), min_e)
    };
    let delta = base_b - &base_a;
    let mut num = mul_int_u64(&base_a, gap);
    let exp = min_e - i64::from(tz);
    for slot in out.iter_mut() {
        num += &delta;
        *slot = round_rational_to_f64(&num, &odd_gap, exp);
    }
}

/// Exact IEEE-754 round-to-nearest-even of `(num / den) · 2^exp`, with `den > 0`.
pub(super) fn round_rational_to_f64(num: &BigInt, den: &BigUint, exp: i64) -> f64 {
    let neg = match num.sign() {
        Sign::NoSign => return 0.0,
        Sign::Minus => true,
        Sign::Plus => false,
    };
    let a = num.magnitude();
    let b = den;
    let diff = a.bits() as i64 - b.bits() as i64;
    let ge = if diff >= 0 {
        *a >= (b << (diff as usize))
    } else {
        (a << ((-diff) as usize)) >= *b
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
        (a << (s as usize), b.clone())
    } else {
        (a.clone(), b << ((-s) as usize))
    };
    let q_big = &num_scaled / &den_scaled;
    let mut q = q_big.iter_u64_digits().next().unwrap_or(0);
    let rem = num_scaled - mul_uint_u64(&den_scaled, q);
    debug_assert!(rem < den_scaled);
    let round_up = match (rem << 1usize).cmp(&den_scaled) {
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
    use std::cell::Cell;

    thread_local! {
        static MUL_STATS: Cell<Option<(usize, u64)>> = const { Cell::new(None) };
    }

    pub(super) fn record_mul(a_bits: u64, b_bits: u64) {
        MUL_STATS.with(|cell| {
            if let Some((muls, pairs)) = cell.get() {
                let a_limbs = a_bits.div_ceil(64).max(1);
                let b_limbs = b_bits.div_ceil(64).max(1);
                cell.set(Some((muls + 1, pairs + a_limbs * b_limbs)));
            }
        });
    }

    fn measure_muls<T>(f: impl FnOnce() -> T) -> (T, usize, u64) {
        MUL_STATS.set(Some((0, 0)));
        let out = f();
        let (muls, pairs) = MUL_STATS.replace(None).unwrap();
        (out, muls, pairs)
    }

    fn big_u(v: u64) -> BigUint {
        BigUint::from(v)
    }

    fn big_i(neg: bool, v: u64) -> BigInt {
        let sign = if v == 0 {
            Sign::NoSign
        } else if neg {
            Sign::Minus
        } else {
            Sign::Plus
        };
        BigInt::from_biguint(sign, BigUint::from(v))
    }

    #[test]
    fn rational_rounding_matches_ieee_boundaries_and_multi_limb_edges() {
        let u = f64::from_bits(1);

        let mut z = BigInt::ZERO;
        assert_eq!(strip_twos(&mut z), 0);
        assert_eq!(sum_rationals(&[]).0.sign(), Sign::NoSign);
        assert_eq!(wide_sum_to_dyadic(&WideSum::default()).1, 0);
        assert_eq!(wide_to_dyadic(Wide::of(0.0)).1, 0);
        let mut cancel_ws = WideSum::default();
        cancel_ws.add(Wide::new(1.0, 100));
        cancel_ws.add(Wide::new(-1.0, 100));
        assert_eq!(wide_sum_to_dyadic(&cancel_ws).0.sign(), Sign::NoSign);

        assert_eq!(round_rational_to_f64(&big_i(false, 0), &big_u(3), 0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(1), 1024), f64::INFINITY);
        assert_eq!(round_rational_to_f64(&big_i(true, 1), &big_u(1), 1024), f64::NEG_INFINITY);
        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(1), -1076).to_bits(), 0.0_f64.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(true, 1), &big_u(1), -1076).to_bits(), (-0.0_f64).to_bits());

        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(1), -1075).to_bits(), 0.0_f64.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(false, 3), &big_u(2), -1075).to_bits(), u.to_bits());
        assert_eq!(round_rational_to_f64(&big_i(false, 3), &big_u(1), -1075).to_bits(), (2.0 * u).to_bits());
        let max_sub_half = (1u64 << 53) - 1;
        assert_eq!(
            round_rational_to_f64(&big_i(false, max_sub_half), &big_u(1), -1075).to_bits(),
            f64::MIN_POSITIVE.to_bits()
        );

        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 53) + 1), &big_u(1), -53), 1.0);
        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 53) + 3), &big_u(1), -53), 1.0_f64.next_up().next_up());
        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 54) - 1), &big_u(1), -53), 2.0);
        assert_eq!(round_rational_to_f64(&big_i(false, (1u64 << 54) - 1), &big_u(1), 970), f64::INFINITY);
        assert_eq!(round_rational_to_f64(&big_i(true, (1u64 << 54) - 1), &big_u(1), 970), f64::NEG_INFINITY);

        let den = (big_u(1) << 65usize) + big_u(1);
        let num = BigInt::from_biguint(Sign::Plus, big_u(1) << 117usize);
        assert_eq!(round_rational_to_f64(&num, &den, -52), 1.0);
        let den_word = (big_u(1) << 128usize) + big_u(1);
        let num_word = BigInt::from_biguint(Sign::Plus, big_u(1) << 128usize);
        assert_eq!(round_rational_to_f64(&num_word, &den_word, 0), 1.0);
        assert_eq!(round_rational_to_f64(&big_i(false, 1), &big_u(3), 0), 1.0 / 3.0);

        let odd_terms = [
            (big_i(false, 1), big_u(3), 0),
            (big_i(false, 1), big_u(5), 0),
            (big_i(false, 1), big_u(7), 0),
        ];
        let (odd_num, odd_den, odd_exp) = sum_rationals(&odd_terms);
        assert_eq!(round_rational_to_f64(&odd_num, &odd_den, odd_exp), 71.0 / 105.0);

        let all_zero_x = [(BigInt::ZERO, big_u(1), 0), (BigInt::ZERO, big_u(1), 0)];
        let nonzero_y = [(big_i(false, 1), big_u(3), 0), (big_i(false, 1), big_u(5), 0)];
        assert_eq!(centered_ratio_exact(&all_zero_x, &nonzero_y), 0.0);

        let odd_y = [
            (big_i(false, 2), big_u(3), 0),
            (big_i(false, 2), big_u(5), 0),
            (big_i(false, 2), big_u(7), 0),
        ];
        assert_eq!(centered_ratio_exact(&odd_terms, &odd_y), 2.0);

        let cancel_left_x = [
            (big_i(false, 1), big_u(3), 0),
            (big_i(true, 1), big_u(3), 0),
            (big_i(false, 1), big_u(5), 10),
        ];
        let cancel_left_y = [
            (big_i(false, 2), big_u(3), 0),
            (big_i(true, 2), big_u(3), 0),
            (big_i(false, 2), big_u(5), 10),
        ];
        assert_eq!(centered_ratio_exact(&cancel_left_x, &cancel_left_y), 2.0);
        let cancel_right_x = [
            (big_i(false, 1), big_u(5), 0),
            (big_i(false, 1), big_u(3), 10),
            (big_i(true, 1), big_u(3), 10),
        ];
        let cancel_right_y = [
            (big_i(false, 3), big_u(5), 0),
            (big_i(false, 3), big_u(3), 10),
            (big_i(true, 3), big_u(3), 10),
        ];
        assert_eq!(centered_ratio_exact(&cancel_right_x, &cancel_right_y), 3.0);
    }

    #[test]
    fn hostile_distinct_denominators_stay_within_tree_cost_bound() {
        let make_terms = |w: usize, base: u64, alt_exp: i64| -> Vec<Rational> {
            (0..w)
                .map(|i| {
                    let den = big_u((1u64 << 52) + base + 2 * (i as u64) + 1);
                    let num = big_i(i % 2 == 1, (1u64 << 52) + 2 * (i as u64) + 3);
                    let exp = if i % 2 == 0 { 0 } else { alt_exp };
                    (num, den, exp)
                })
                .collect()
        };

        let (_, m32, p32) = measure_muls(|| sum_rationals(&make_terms(32, 0, 0)));
        let (_, m64, p64) = measure_muls(|| sum_rationals(&make_terms(64, 0, 0)));
        let (_, m128, p128) = measure_muls(|| sum_rationals(&make_terms(128, 0, 0)));
        assert!(
            m32 <= 3 * 31 && m64 <= 3 * 63 && m128 <= 3 * 127,
            "sum_rationals muls must be <= 3(W - 1): m32={m32}, m64={m64}, m128={m128}"
        );
        assert!(
            p64 * 10 <= p32 * 45 && p128 * 10 <= p64 * 45,
            "sum_rationals limb-pair work grew super-quadratically: p32={p32}, p64={p64}, p128={p128}"
        );
        assert!(
            p128 <= 3 * 128 * 128,
            "sum_rationals limb-pair work exceeded 3*W^2: p128={p128}"
        );

        let (_, em64, ep64) = measure_muls(|| sum_rationals(&make_terms(64, 0, 4000)));
        let (_, em128, ep128) = measure_muls(|| sum_rationals(&make_terms(128, 0, 4000)));
        assert!(em64 <= 3 * 63 && em128 <= 3 * 127, "alt-exp muls: em64={em64}, em128={em128}");
        assert!(
            ep128 * 10 <= ep64 * 45,
            "alt-exp limb-pair work grew beyond tree bound: ep64={ep64}, ep128={ep128}"
        );

        let same_den: Vec<Rational> = (0..64)
            .map(|i| (big_i(false, i as u64 + 1), big_u(3), 0))
            .collect();
        let (_, dup_muls, _) = measure_muls(|| sum_rationals(&same_den));
        assert_eq!(dup_muls, 0);

        let (_, cm32, cp32) = measure_muls(|| {
            centered_ratio_exact(&make_terms(32, 0, 0), &make_terms(32, 1000, 0))
        });
        let (_, cm64, cp64) = measure_muls(|| {
            centered_ratio_exact(&make_terms(64, 0, 0), &make_terms(64, 1000, 0))
        });
        assert!(
            cm32 <= 16 * 32 && cm64 <= 16 * 64,
            "centered_ratio_exact muls must be <= 16W: cm32={cm32}, cm64={cm64}"
        );
        assert!(
            cp64 * 10 <= cp32 * 45,
            "centered_ratio_exact limb-pair work grew super-quadratically: cp32={cp32}, cp64={cp64}"
        );
    }

    #[test]
    fn interpolate_linear_gap_rounds_exact_rational_once() {
        let q = f64::from_bits(1);
        let mut empty = [];
        interpolate_linear_gap(1.0, 2.0, &mut empty);

        let mut same = [0.0; 2];
        interpolate_linear_gap(-0.0, -0.0, &mut same);
        assert!(same.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()));

        let mut fwd = [0.0; 7];
        interpolate_linear_gap(0.0, 4.0 * q, &mut fwd);
        assert_eq!(fwd, [0.0, q, 2.0 * q, 2.0 * q, 2.0 * q, 3.0 * q, 4.0 * q]);

        let mut rev = [0.0; 7];
        interpolate_linear_gap(4.0 * q, 0.0, &mut rev);
        assert_eq!(rev, [4.0 * q, 3.0 * q, 2.0 * q, 2.0 * q, 2.0 * q, q, 0.0]);

        let lo = -((1u64 << 52) as f64);
        let hi = ((1u64 << 52) + 1) as f64;
        let mut mid = [0.0; 1];
        interpolate_linear_gap(lo, hi, &mut mid);
        assert_eq!(mid[0], 0.5);
        interpolate_linear_gap(hi, lo, &mut mid);
        assert_eq!(mid[0], 0.5);

        let mut wide = [0.0; 3];
        interpolate_linear_gap(-1e308, 1e308, &mut wide);
        assert_eq!(wide, [-5e307, 0.0, 5e307]);

        let mut inf_gap = [0.0; 1];
        interpolate_linear_gap(f64::INFINITY, 1.0, &mut inf_gap);
        assert_eq!(inf_gap[0], f64::INFINITY);
        interpolate_linear_gap(f64::INFINITY, f64::NEG_INFINITY, &mut inf_gap);
        assert!(inf_gap[0].is_nan());
    }
}
