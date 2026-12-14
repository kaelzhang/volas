//! Decimal arithmetic on binary numbers — the one owner of every "scale by a power of ten"
//! conversion: rounding a value to `k` decimal places, and reading a scaled decimal
//! (`mantissa · 10^-scale`, an Arrow `Decimal128` / `Decimal256`) as a float.
//!
//! Every result is the correctly rounded one: rounding is half-to-even on the float's
//! exact value at the `k`-th decimal place (Python's `round`), and a decimal becomes the
//! float nearest to it.

use crate::ieee::unbiased_exponent;

mod sealed {
    pub trait Sealed: Sized {
        fn round_slice_concrete(v: &[Self], k: i32) -> Option<Vec<Self>>;
    }
    impl Sealed for f64 {
        fn round_slice_concrete(v: &[Self], k: i32) -> Option<Vec<Self>> {
            super::round_slice_impl(v, k)
        }
    }
    impl Sealed for f32 {
        fn round_slice_concrete(v: &[Self], k: i32) -> Option<Vec<Self>> {
            super::round_slice_impl(v, k)
        }
    }
}

/// Largest integer magnitude (`2^53`) where every consecutive integer is exact in `f64`.
const F64_EXACT_INT: u128 = 1 << f64::MANTISSA_DIGITS;

/// A float type decimal rounding produces (`f64` / `f32`), computed through `f64`, which
/// holds every `f32` exactly.
pub trait RoundFloat: sealed::Sealed + Copy + std::str::FromStr {
    /// Significand bits, the implicit one included.
    const DIGITS: u32;
    /// The exponent of the smallest step (the least subnormal).
    const MIN_STEP_EXP: i32;
    /// The largest `k` for which `10^k` is exact in this type.
    const EXACT_POW10: i32;
    fn to_f64(self) -> f64;
    /// The value nearest to `x` (`x` already rounded to `f64`: callers pass only values
    /// for which that double rounding is provably exact).
    fn from_f64(x: f64) -> Self;
    /// The value nearest to the integer `n`.
    fn from_i128(n: i128) -> Self;
    fn is_finite(self) -> bool;
}

impl RoundFloat for f64 {
    const DIGITS: u32 = f64::MANTISSA_DIGITS;
    const MIN_STEP_EXP: i32 = -1074;
    const EXACT_POW10: i32 = 22;
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(x: f64) -> f64 {
        x
    }
    fn from_i128(n: i128) -> f64 {
        n as f64
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
}

impl RoundFloat for f32 {
    const DIGITS: u32 = f32::MANTISSA_DIGITS;
    const MIN_STEP_EXP: i32 = -149;
    const EXACT_POW10: i32 = 10;
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f64(x: f64) -> f32 {
        x as f32
    }
    fn from_i128(n: i128) -> f32 {
        n as f32
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
}

/// Past this many decimal places every float is already whole in them: the smallest
/// `f64` step, `2^-1074 ≈ 4.9e-324`, exceeds `10^-324`.
const MAX_PLACES: i32 = 350;

/// `x` rounded half-to-even at the `k`-th decimal place (`k < 0`: to a multiple of
/// `10^-k`), the float nearest to that decimal; NaN / ±inf / ±0 pass through. `None`
/// when the result lies past the float range (`round(1.7e308, -308)` is `2e308`).
#[inline(always)]
pub fn round<F: RoundFloat>(x: F, k: i32) -> Option<F> {
    let v = x.to_f64();
    if !x.is_finite() || v == 0.0 {
        return Some(x);
    }
    if k >= 0 { round_places(x, k) } else { round_tens(x, k.unsigned_abs()) }
}

/// [`round`] of every value of a slice at `k` places, with a result past the float
/// range reported once (`None`).
pub fn round_slice<F: RoundFloat>(v: &[F], k: i32) -> Option<Vec<F>> {
    F::round_slice_concrete(v, k)
}

fn round_slice_impl<F: RoundFloat>(v: &[F], k: i32) -> Option<Vec<F>> {
    if (0..=F::EXACT_POW10).contains(&k) {
        return Some(round_places_slice(v, k));
    }
    let (mut out, rest) = if (-15..0).contains(&k) {
        round_tens_slice(v, k.unsigned_abs())
    } else {
        (v.to_vec(), true)
    };
    if !rest {
        return Some(out);
    }
    let overflow = round_remaining(v, &mut out, k);
    (!overflow).then_some(out)
}

crate::fma_dispatch! {
/// Finish the cells left by the fast loops. In particular, a float32 request
/// between 11 and 22 places can use an exact product for every remaining cell.
fn round_remaining[F: RoundFloat](v: &[F], out: &mut [F], k: i32) -> bool {
    let fast = (-15..0).contains(&k);
    // Past EXACT_POW10 only values up to whole_from can change.
    let whole = if k > F::EXACT_POW10 { whole_from::<F>(k.min(MAX_PLACES)) } else { f64::INFINITY };
    let mut overflow = false;
    for (o, &x) in out.iter_mut().zip(v) {
        let a = x.to_f64().abs();
        if (fast && a < TENS_FAST_BELOW) || a > whole {
            continue;
        }
        match round(x, k) {
            Some(r) => *o = r,
            None => overflow = true,
        }
    }
    overflow
}
}

/// The magnitude below which [`round_tens_slice`] is exact: `2^52`.
const TENS_FAST_BELOW: f64 = 4_503_599_627_370_496.0;

/// The least power of two from which every `F` above it is whole at `k >= 0` places.
fn whole_from<F: RoundFloat>(k: i32) -> f64 {
    let e = (F::DIGITS as f64 - 1.0 - k as f64 * std::f64::consts::LOG2_10).floor() as i32 + 1;
    2f64.powi(e)
}

crate::fma_dispatch! {
/// [`round_slice`] at `0 <= k <= F::EXACT_POW10`.
fn round_places_slice[F: RoundFloat](v: &[F], k: i32) -> Vec<F> {
    let (scale, whole) = (POW10[k as usize], whole_from::<F>(k));
    v.iter()
        .map(|&x| {
            let v = x.to_f64();
            let p = v * scale;
            let e = v.mul_add(scale, -p);
            let n = p.round_ties_even();
            let d = p - n;
            let past = d.abs() == 0.5 && d * e > 0.0;
            let n = if past { n + (d + d) } else { n };
            let rounded = F::from_f64(n / scale);
            if v.abs() <= whole { rounded } else { x }
        })
        .collect()
}
}

crate::fma_dispatch! {
/// [`round_slice`] at `-15 <= -j < 0` for `|v| <` [`TENS_FAST_BELOW`], and whether any
/// other value (past it, NaN, ±inf) is left for the caller to fill in.
fn round_tens_slice[F: RoundFloat](v: &[F], j: u32) -> (Vec<F>, bool) {
    let tens = POW10[j as usize];
    let half = tens / 2.0;
    let mut rest = false;
    let out = v
        .iter()
        .map(|&x| {
            let v = x.to_f64();
            rest |= v.abs() >= TENS_FAST_BELOW || v.is_nan();
            let n = (v / tens).round_ties_even();
            let r = (-n).mul_add(tens, v);
            let a = r.abs();
            let odd = (n * 0.5).round_ties_even() != n * 0.5;
            let n = if a > half || (a == half && odd) { n + 1f64.copysign(r) } else { n };
            F::from_f64(n * tens)
        })
        .collect();
    (out, rest)
}
}

/// [`round`] at `k >= 0` places.
#[inline(always)]
fn round_places<F: RoundFloat>(x: F, k: i32) -> Option<F> {
    let v = x.to_f64();
    if k > MAX_PLACES || step_exceeds_place::<F>(v, k) {
        return Some(x);
    }
    if k > 22 {
        return Some(parse_decimal(&format!("{v:.*}", k as usize)));
    }
    let scale = POW10[k as usize];
    let p = v * scale;
    let e = v.mul_add(scale, -p);
    let n = p.round_ties_even();
    let d = p - n;
    let whole = if d.abs() == 0.5 && e != 0.0 && e.signum() == d.signum() { n + d.signum() } else { n };
    Some(if k <= F::EXACT_POW10 {
        F::from_f64(whole / scale)
    } else {
        parse_decimal(&format!("{whole:.0}e-{k}"))
    })
}

/// Whether the step from `v` toward zero (in the float type `F`) is at least `10^-k`.
fn step_exceeds_place<F: RoundFloat>(v: f64, k: i32) -> bool {
    let power_of_two = v.to_bits() & ((1 << 52) - 1) == 0;
    let exp = unbiased_exponent(v).unwrap();
    let q = (exp - F::DIGITS as i32 + 1 - i32::from(power_of_two)).max(F::MIN_STEP_EXP);
    let m = -q - k;
    m <= 0 || k as f64 * LOG2_5 > m as f64
}

/// `log2 5`.
const LOG2_5: f64 = std::f64::consts::LOG2_10 - 1.0;

/// [`round`] at `-j` places: to the nearest multiple of `10^j`, computed exactly.
fn round_tens<F: RoundFloat>(x: F, j: u32) -> Option<F> {
    let v = x.to_f64();
    let zero = Some(F::from_f64(0.0f64.copysign(v)));
    if v.abs() < 0.5 || j >= 309 {
        return zero;
    }
    let finish = |n: u128| {
        let out = F::from_i128(n as i128 * if v < 0.0 { -1 } else { 1 });
        if n == 0 { zero } else { out.is_finite().then_some(out) }
    };
    let (whole, frac) = (v.abs().trunc(), v.abs().fract());
    if whole < 2f64.powi(63) && j <= 18 {
        return finish(nearest_multiple_u64(whole as u64, frac > 0.0, 10u64.pow(j)) as u128);
    }
    if whole < 2f64.powi(126) && j <= 37 {
        return finish(nearest_multiple_u128(whole as u128, frac > 0.0, 10u128.pow(j)));
    }
    let digits = format!("{:.0}", v.abs());
    let j = j as usize;
    if digits.len() < j {
        return zero;
    }
    let (head, tail) = digits.split_at(digits.len() - j);
    let mut head = head.as_bytes().to_vec();
    let first = tail.as_bytes()[0];
    let rest_zero = tail.bytes().skip(1).all(|b| b == b'0');
    let odd = head.last().is_some_and(|&b| (b - b'0') % 2 == 1);
    if first > b'5' || (first == b'5' && (!rest_zero || odd)) {
        increment(&mut head);
    }
    if head.iter().all(|&b| b == b'0') {
        return zero;
    }
    let sign = if v < 0.0 { "-" } else { "" };
    let out: F = parse_decimal(&format!("{sign}{}e{j}", String::from_utf8(head).unwrap()));
    out.is_finite().then_some(out)
}

macro_rules! nearest_multiple {
    ($name:ident, $t:ty) => {
        fn $name(whole: $t, past: bool, t: $t) -> $t {
            let (q, r) = (whole / t, whole % t);
            let half = t / 2;
            let up = r > half || (r == half && (past || q % 2 == 1));
            (q + <$t>::from(up)) * t
        }
    };
}
nearest_multiple!(nearest_multiple_u64, u64);
nearest_multiple!(nearest_multiple_u128, u128);

/// Add one to a decimal digit string, carrying (`"99"` → `"100"`).
fn increment(digits: &mut Vec<u8>) {
    for b in digits.iter_mut().rev() {
        if *b == b'9' {
            *b = b'0';
        } else {
            *b += 1;
            return;
        }
    }
    digits.insert(0, b'1');
}

/// The float nearest to a decimal text Rust's formatting produced.
fn parse_decimal<F: RoundFloat>(text: &str) -> F {
    text.parse().ok().expect("formatted decimals parse")
}

/// Exact powers of ten `10^0 ..= 10^22`, every one a `f64`.
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// The float nearest to the scaled decimal `mantissa · 10^-scale` (an Arrow
/// `Decimal128`); `None` past the `f64` range.
pub fn scaled_to_f64(mantissa: i128, scale: i32) -> Option<f64> {
    if mantissa.unsigned_abs() <= F64_EXACT_INT && scale.unsigned_abs() <= 22 {
        let (m, p) = (mantissa as f64, POW10[scale.unsigned_abs() as usize]);
        return Some(if scale >= 0 { m / p } else { m * p });
    }
    scaled_text_to_f64(&mantissa.to_string(), scale)
}

/// [`scaled_to_f64`] of a mantissa given as its decimal digits (a `Decimal256`, wider
/// than `i128`). Returns `None` if `mantissa` is not valid decimal digits or the value
/// is outside the finite `f64` range.
pub fn scaled_text_to_f64(mantissa: &str, scale: i32) -> Option<f64> {
    let digits = mantissa.strip_prefix('-').or_else(|| mantissa.strip_prefix('+')).unwrap_or(mantissa);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let out: f64 = format!("{mantissa}e{}", -(scale as i64)).parse().ok()?;
    out.is_finite().then_some(out)
}

/// Round an int to `decimals` places: identity for `decimals >= 0`; for negative
/// `decimals`, banker's round to the nearest `10^|decimals|` multiple (integer
/// arithmetic, exact for all i64). `None` on `i64` overflow.
pub fn round_i64(x: i64, decimals: i32) -> Option<i64> {
    if decimals >= 0 {
        return Some(x);
    }
    let Some(factor) = 10u128.checked_pow(decimals.unsigned_abs()) else {
        return Some(0);
    };
    let m = nearest_multiple_u128(u128::from(x.unsigned_abs()), false, factor) as i128;
    i64::try_from(if x < 0 { -m } else { m }).ok()
}

#[cfg(test)]
mod tests;
