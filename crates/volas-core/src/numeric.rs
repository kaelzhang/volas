//! Numeric element operations shared by the cumulative, arithmetic and clipping kernels.
//! The column's validity determines which values participate in these kernels.
//! IEEE NaN and infinities are valid float values.
//!
//! Integer arithmetic is checked (`checked_*`): an overflowing result is an
//! [`overflow`] error in every build profile, never a wrap (pandas /
//! NumPy) and never a debug-only panic.

use crate::column::Column;
use crate::dtype::DType;
use crate::error::VolasError;

/// Numeric operations on a single `f32`, `f64`, `i32` or `i64` value.
pub trait Numeric: Copy + PartialOrd {
    /// The column dtype backed by this element type.
    const DTYPE: DType;
    /// Additive identity (cumsum seed).
    const ZERO: Self;
    /// Multiplicative identity (cumprod seed).
    const ONE: Self;

    /// Wrap a computed buffer back into a `Column` of this element's dtype.
    fn into_column(values: Vec<Self>) -> Column;

    /// Whether this value is an IEEE NaN.
    fn is_nan_value(self) -> bool;
    /// Widen to f64 (lossless for both supported types within range).
    fn to_f64(self) -> f64;
    /// Narrow from f64 losslessly, or `None` when the value would not fit
    /// (non-integral / out of range / `NaN` for i64). Powers the keep-vs-promote
    /// decision in clip / where / mask / assignment.
    fn try_from_f64(x: f64) -> Option<Self>;

    /// Checked add: `None` when an integer result overflows the type. A float never
    /// overflows here — IEEE gives `±inf` — so the float impls are always `Some`.
    fn checked_add(self, other: Self) -> Option<Self>;
    /// Checked subtract (see [`checked_add`](Self::checked_add)).
    fn checked_sub(self, other: Self) -> Option<Self>;
    /// Checked multiply (see [`checked_add`](Self::checked_add)).
    fn checked_mul(self, other: Self) -> Option<Self>;
    /// Checked absolute value: `abs(i64::MIN)` has no `i64` result, so it is `None`.
    fn checked_abs(self) -> Option<Self>;
}

/// The error every checked integer kernel raises when a result leaves its dtype's
/// range — pandas / NumPy wrap silently instead.
pub fn overflow(dtype: DType, op: &str) -> VolasError {
    VolasError::Overflow(format!(
        "{dtype} overflow in {op}; integer results never wrap — cast to float64 first \
         if an approximate result is acceptable"
    ))
}

impl Numeric for f64 {
    const DTYPE: DType = DType::F64;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn into_column(values: Vec<Self>) -> Column {
        Column::f64(values)
    }
    #[inline]
    fn is_nan_value(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn try_from_f64(x: f64) -> Option<Self> {
        Some(x)
    }
    #[inline]
    fn checked_add(self, other: Self) -> Option<Self> {
        Some(self + other)
    }
    #[inline]
    fn checked_sub(self, other: Self) -> Option<Self> {
        Some(self - other)
    }
    #[inline]
    fn checked_mul(self, other: Self) -> Option<Self> {
        Some(self * other)
    }
    #[inline]
    fn checked_abs(self) -> Option<Self> {
        Some(self.abs())
    }
}

impl Numeric for f32 {
    const DTYPE: DType = DType::F32;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn into_column(values: Vec<Self>) -> Column {
        Column::f32(values)
    }
    #[inline]
    fn is_nan_value(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn try_from_f64(x: f64) -> Option<Self> {
        Some(x as f32) // f32 absorbs any float (with rounding), like f64
    }
    #[inline]
    fn checked_add(self, other: Self) -> Option<Self> {
        Some(self + other)
    }
    #[inline]
    fn checked_sub(self, other: Self) -> Option<Self> {
        Some(self - other)
    }
    #[inline]
    fn checked_mul(self, other: Self) -> Option<Self> {
        Some(self * other)
    }
    #[inline]
    fn checked_abs(self) -> Option<Self> {
        Some(self.abs())
    }
}

impl Numeric for i32 {
    const DTYPE: DType = DType::I32;
    const ZERO: Self = 0;
    const ONE: Self = 1;

    #[inline]
    fn into_column(values: Vec<Self>) -> Column {
        Column::i32(values)
    }
    #[inline]
    fn is_nan_value(self) -> bool {
        false
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn try_from_f64(x: f64) -> Option<Self> {
        exact_into(ExactValue::Float(x), ExactTarget::I32).ok().map(ExactConverted::as_i32)
    }
    #[inline]
    fn checked_add(self, other: Self) -> Option<Self> {
        i32::checked_add(self, other)
    }
    #[inline]
    fn checked_sub(self, other: Self) -> Option<Self> {
        i32::checked_sub(self, other)
    }
    #[inline]
    fn checked_mul(self, other: Self) -> Option<Self> {
        i32::checked_mul(self, other)
    }
    #[inline]
    fn checked_abs(self) -> Option<Self> {
        i32::checked_abs(self)
    }
}

impl Numeric for i64 {
    const DTYPE: DType = DType::I64;
    const ZERO: Self = 0;
    const ONE: Self = 1;

    #[inline]
    fn into_column(values: Vec<Self>) -> Column {
        Column::i64(values)
    }
    #[inline]
    fn is_nan_value(self) -> bool {
        false
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn try_from_f64(x: f64) -> Option<Self> {
        exact_into(ExactValue::Float(x), ExactTarget::I64).ok().map(ExactConverted::as_i64)
    }
    #[inline]
    fn checked_add(self, other: Self) -> Option<Self> {
        i64::checked_add(self, other)
    }
    #[inline]
    fn checked_sub(self, other: Self) -> Option<Self> {
        i64::checked_sub(self, other)
    }
    #[inline]
    fn checked_mul(self, other: Self) -> Option<Self> {
        i64::checked_mul(self, other)
    }
    #[inline]
    fn checked_abs(self) -> Option<Self> {
        i64::checked_abs(self)
    }
}

// --- dtype promotion (single source of truth for pandas 3.0 result dtypes) ---

/// Result dtype of a binary arithmetic op (`+` `-` `*`) by operand *type*
/// (numpy-style promotion): same numeric dtype stays (`f32+f32→f32`,
/// `i32+i32→i32`); same kind widens (`f32+f64→f64`, `i32+i64→i64`); mixed
/// int+float → `f64` (safe); bool counts as `i32`. Type-based, matching pandas
/// (`int * 2.0 → float64`); the value-based rule is [`fits`] (clip / where /
/// assign). (`/` is always f64.)
pub fn binary_supertype(a: DType, b: DType) -> DType {
    use DType::{Bool, F32, F64, I32, I64};
    if a == b && matches!(a, F64 | F32 | I64 | I32) {
        return a;
    }
    let int_like = |d| matches!(d, I64 | I32 | Bool);
    if a.is_float() || b.is_float() {
        if a.is_float() && b.is_float() {
            // both float -> the wider one
            if a == F64 || b == F64 { F64 } else { F32 }
        } else {
            F64 // int + float -> f64
        }
    } else if int_like(a) && int_like(b) {
        // both int (bool counts) -> the wider one (bool -> i32)
        if a == I64 || b == I64 { I64 } else { I32 }
    } else {
        F64
    }
}

// --- int64 <-> float exactness (the one owner of the range / exactness rule) ---
//
// Two distinct questions, both answered only here:
// - STORAGE: may this integer be stored as a float without changing
//   its value? Yes exactly when it round-trips (`i64_to_f64_exact`), e.g. 2^60 does,
//   2^53 + 1 does not.
// - MATH: may this integer enter float64 arithmetic? Only inside the
//   contiguous exact range |x| <= 2^53 (`in_f64_domain`), where every neighbour is
//   representable too; past it a float64 result is not a function of the exact
//   input, so the operation raises.

/// The float64 integer range: every integer with `|x| <= 2^53` is exactly
/// representable, and so are all its neighbours.
pub const F64_EXACT_INT: u64 = 1 << f64::MANTISSA_DIGITS;

/// Whether integer `x` may enter float64 math (`|x| <= 2^53`).
#[inline]
pub fn in_f64_domain(x: i64) -> bool {
    // Shift the signed interval to an unsigned interval so one comparison
    // admits both endpoints and rejects i64::MIN as well.
    (x as u64).wrapping_add(F64_EXACT_INT) <= 2 * F64_EXACT_INT
}

/// The error a float64-domain operation raises for an integer past 2^53.
pub fn outside_f64_domain(x: i64, op: &str) -> VolasError {
    VolasError::PrecisionLoss(format!(
        "{op}: the int64 value {x} is outside the float64-exact range |x| <= 2^53, so \
         a float64 result would not be exact"
    ))
}

/// Convert a present float at `row` to `bool` under the exactness contract:
/// `0.0` / `-0.0` -> `false`, nonzero finite / `±inf` -> `true`, `NaN` ->
/// `InvalidCastValue` with the canonical row-indexed message.
#[inline]
pub fn float_to_bool_at(row: usize, value: f64) -> crate::Result<bool> {
    exact_into(ExactValue::Float(value), ExactTarget::Bool)
        .map(ExactConverted::as_bool)
        .map_err(|err| err.map_message(|_| format!("cannot convert NaN at row {row} to bool")))
}

/// A numeric value tested for exact conversion into an [`ExactTarget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExactValue {
    Int(i128),
    Float(f64),
}

/// A fixed-width numeric target dtype for exact conversion checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactTarget {
    Signed { bits: u16 },
    Unsigned { bits: u16 },
    Float16,
    F32,
    F64,
    /// Extended-precision float (e.g. 80-bit or 128-bit `longdouble`), which
    /// holds every `i64` exactly.
    FloatWide,
    Bool,
}

impl ExactTarget {
    pub const I32: Self = Self::Signed { bits: 32 };
    pub const I64: Self = Self::Signed { bits: 64 };

    /// Map a volas numeric [`DType`] to its [`ExactTarget`].
    #[inline]
    pub fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::I32 => Some(Self::I32),
            DType::I64 => Some(Self::I64),
            DType::F32 => Some(Self::F32),
            DType::F64 => Some(Self::F64),
            _ => None,
        }
    }

    /// Inclusive `(min, max)` bounds for an integer target (up to 64 bits).
    #[inline]
    pub fn integer_bounds(self) -> Option<(i128, i128)> {
        match self {
            Self::Signed { bits } if (1..=64).contains(&bits) => {
                let half = 1_i128 << (bits - 1);
                Some((-half, half - 1))
            }
            Self::Unsigned { bits } if (1..=64).contains(&bits) => {
                Some((0, (1_i128 << bits) - 1))
            }
            _ => None,
        }
    }
}

impl std::fmt::Display for ExactTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Signed { bits } => write!(f, "int{bits}"),
            Self::Unsigned { bits } => write!(f, "uint{bits}"),
            Self::Float16 => f.write_str("float16"),
            Self::F32 => f.write_str("float32"),
            Self::F64 => f.write_str("float64"),
            Self::FloatWide => f.write_str("floating dtype"),
            Self::Bool => f.write_str("bool"),
        }
    }
}

/// The converted numeric value returned by [`exact_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExactConverted {
    Int(i128),
    F32(f32),
    F64(f64),
    Bool(bool),
}

impl ExactConverted {
    #[inline]
    pub fn as_i128(self) -> i128 {
        match self {
            Self::Int(n) => n,
            _ => unreachable!("expected integer exact conversion result"),
        }
    }

    #[inline]
    pub fn as_i64(self) -> i64 {
        self.as_i128() as i64
    }

    #[inline]
    pub fn as_i32(self) -> i32 {
        self.as_i128() as i32
    }

    #[inline]
    pub fn as_f32(self) -> f32 {
        match self {
            Self::F32(x) => x,
            _ => unreachable!("expected float32 exact conversion result"),
        }
    }

    #[inline]
    pub fn as_f64(self) -> f64 {
        match self {
            Self::F64(x) => x,
            Self::F32(x) => f64::from(x),
            _ => unreachable!("expected float64 exact conversion result"),
        }
    }

    #[inline]
    pub fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            _ => unreachable!("expected bool exact conversion result"),
        }
    }
}

/// Significant bit span of `|value|`: the minimum mantissa width needed to
/// represent `value` exactly in IEEE binary floating point.
#[inline]
pub fn int_bits(value: i128) -> u32 {
    let bits = value.unsigned_abs();
    if bits == 0 {
        0
    } else {
        u128::BITS - bits.leading_zeros() - bits.trailing_zeros()
    }
}

#[cold]
#[inline(never)]
fn err_invalid_cast(value: &dyn std::fmt::Display, target: ExactTarget) -> VolasError {
    VolasError::InvalidCastValue(format!("{value} is not exactly representable as {target}"))
}

#[cold]
#[inline(never)]
fn err_overflow(value: &dyn std::fmt::Display, target: ExactTarget) -> VolasError {
    VolasError::Overflow(format!("{value} is out of the {target} range"))
}

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn err_precision_loss(value: &dyn std::fmt::Display, target: ExactTarget) -> VolasError {
    VolasError::PrecisionLoss(format!("{value} is not exactly representable as {target}"))
}

/// Losslessly convert an IEEE 754 binary16 bit pattern to `f64`
/// (preserving `NaN`, `±inf`, `±0.0`, subnormals, and normals).
#[inline]
pub fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = u64::from((bits >> 15) & 1) << 63;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    match exp {
        0 => {
            if frac == 0 {
                f64::from_bits(sign)
            } else {
                // Subnormal: (-1)^sign * frac * 2^-24
                let shift = frac.leading_zeros() - 21; // 1..=10
                let norm_frac = u64::from((frac << shift) & 0x3ff) << 42;
                let norm_exp = u64::from(1023 - 14 - shift) << 52;
                f64::from_bits(sign | norm_exp | norm_frac)
            }
        }
        0x1f => {
            if frac == 0 {
                f64::from_bits(sign | (0x7ff_u64 << 52))
            } else {
                // Quiet NaN preserving sign and payload bits.
                f64::from_bits(sign | (0x7ff_u64 << 52) | (1_u64 << 51) | (u64::from(frac) << 42))
            }
        }
        _ => {
            let f64_exp = u64::from(exp + (1023 - 15)) << 52;
            let f64_frac = u64::from(frac) << 42;
            f64::from_bits(sign | f64_exp | f64_frac)
        }
    }
}

/// The single owner of exact value-to-target conversion and error classification:
/// - `NaN` → integer raises `VolasError::InvalidCastValue`;
/// - `±inf` or an out-of-range value raises `VolasError::Overflow`;
/// - a fractional float → integer or an integer outside the float target's
///   exact mantissa width (`float16` 11 bits, `float32` 24 bits, `float64` 53 bits)
///   raises `VolasError::PrecisionLoss`;
/// - `-0.0` → integer converts to `0`;
/// - a finite float → narrower float uses IEEE nearest rounding (overflowing
///   the narrower float's finite range raises `VolasError::Overflow`).
#[inline]
pub fn exact_into(value: ExactValue, target: ExactTarget) -> crate::Result<ExactConverted> {
    const FLOAT16_MAX_INT: u128 = 65_504;
    // IEEE binary16 max finite is 65504 (odd significand, ULP = 32); round-to-nearest-even
    // overflows to +/-inf at |x| >= 65504 + 16 = 65520.
    const FLOAT16_OVERFLOW: f64 = 65_520.0;
    let integer_bounds = |target: ExactTarget| {
        target.integer_bounds().ok_or_else(|| {
            VolasError::UnsupportedDType(format!("unsupported integer target {target:?}"))
        })
    };
    match (value, target) {
        (ExactValue::Int(n), ExactTarget::Signed { .. } | ExactTarget::Unsigned { .. }) => {
            let (min, max) = integer_bounds(target)?;
            if (min..=max).contains(&n) {
                Ok(ExactConverted::Int(n))
            } else {
                Err(err_overflow(&n, target))
            }
        }
        (ExactValue::Float(x), ExactTarget::Signed { .. } | ExactTarget::Unsigned { .. }) => {
            let (min, max) = integer_bounds(target)?;
            if x.is_nan() {
                return Err(err_invalid_cast(&x, target));
            }
            if x.is_infinite() {
                return Err(err_overflow(&x, target));
            }
            if x.fract() != 0.0 {
                return Err(err_precision_loss(&x, target));
            }
            // Any integral float outside [-2^63, 2^64) is outside every <=64-bit
            // signed/unsigned integer target.
            if !(-9_223_372_036_854_775_808.0..18_446_744_073_709_551_616.0).contains(&x) {
                return Err(err_overflow(&x, target));
            }
            let n = x as i128; // -0.0 becomes 0
            if (min..=max).contains(&n) {
                Ok(ExactConverted::Int(n))
            } else {
                Err(err_overflow(&x, target))
            }
        }
        (ExactValue::Int(n), ExactTarget::Float16) => {
            if n.unsigned_abs() > FLOAT16_MAX_INT {
                Err(err_overflow(&n, target))
            } else if int_bits(n) > 11 {
                Err(err_precision_loss(&n, target))
            } else {
                Ok(ExactConverted::F32(n as f32))
            }
        }
        (ExactValue::Int(n), ExactTarget::F32) => {
            if int_bits(n) > 24 {
                Err(err_precision_loss(&n, target))
            } else {
                Ok(ExactConverted::F32(n as f32))
            }
        }
        (ExactValue::Int(n), ExactTarget::F64) => {
            if int_bits(n) > 53 {
                Err(err_precision_loss(&n, target))
            } else {
                Ok(ExactConverted::F64(n as f64))
            }
        }
        (ExactValue::Int(n), ExactTarget::FloatWide) => {
            if int_bits(n) > 64 {
                Err(err_precision_loss(&n, target))
            } else {
                Ok(ExactConverted::Int(n))
            }
        }
        (ExactValue::Float(x), ExactTarget::Float16) => {
            if x.is_finite() && x.abs() >= FLOAT16_OVERFLOW {
                Err(err_overflow(&x, target))
            } else {
                Ok(ExactConverted::F32(x as f32))
            }
        }
        (ExactValue::Float(x), ExactTarget::F32) => {
            let f = x as f32;
            if f.is_finite() || !x.is_finite() {
                Ok(ExactConverted::F32(f))
            } else {
                Err(err_overflow(&x, target))
            }
        }
        (ExactValue::Float(x), ExactTarget::F64 | ExactTarget::FloatWide) => {
            Ok(ExactConverted::F64(x))
        }
        (ExactValue::Float(x), ExactTarget::Bool) => {
            if x.is_nan() {
                Err(VolasError::InvalidCastValue("cannot convert NaN to bool".into()))
            } else {
                Ok(ExactConverted::Bool(x != 0.0))
            }
        }
        (ExactValue::Int(n), ExactTarget::Bool) => Ok(ExactConverted::Bool(n != 0)),
    }
}

/// Exactness check for an integer outside `i128` converted to a floating target.
/// `as_f64` is `Some(f)` when the integer fits in finite `f64`, and
/// `roundtrip_f64` reports whether `f` equals the integer exactly.
pub fn exact_wide_int_to_float(
    as_f64: Option<f64>,
    roundtrip_f64: bool,
    target: ExactTarget,
    display: &dyn std::fmt::Display,
) -> crate::Result<f64> {
    let f = match target {
        ExactTarget::F64 | ExactTarget::FloatWide => match as_f64 {
            Some(f) if f.is_finite() => f,
            _ => return Err(err_overflow(display, target)),
        },
        ExactTarget::F32 => match as_f64 {
            Some(f) if (f as f32).is_finite() => f,
            _ => return Err(err_overflow(display, target)),
        },
        ExactTarget::Float16
        | ExactTarget::Signed { .. }
        | ExactTarget::Unsigned { .. }
        | ExactTarget::Bool => {
            return Err(err_overflow(display, target));
        }
    };
    let narrow_ok = !matches!(target, ExactTarget::F32) || f64::from(f as f32) == f;
    if !(narrow_ok && roundtrip_f64) {
        return Err(err_precision_loss(display, target));
    }
    Ok(f)
}

/// Exactness refusal for an integer whose magnitude exceeds `i128` (or a
/// fixed-width integer target).
#[cold]
#[inline(never)]
pub fn exact_wide_int_overflow(
    target: ExactTarget,
    display: &dyn std::fmt::Display,
) -> VolasError {
    err_overflow(display, target)
}

/// `x` as an `f64` when the conversion is exact (it round-trips), else `None`.
#[inline]
pub fn i64_to_f64_exact(x: i64) -> Option<f64> {
    exact_into(ExactValue::Int(i128::from(x)), ExactTarget::F64).ok().map(ExactConverted::as_f64)
}

/// Exact order of an integer against a float, `None` when the float is `NaN`:
/// no float64 round trip, so `2^53 + 1 > 2^53` (NumPy compares in
/// float64 and calls them equal).
pub fn cmp_i64_f64(a: i64, b: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering::{Greater, Less};
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    if b.is_nan() {
        None
    } else if b >= TWO_63 {
        Some(Less)
    } else if b < -TWO_63 {
        Some(Greater)
    } else {
        // b in [-2^63, 2^63): its integral part is an exact i64, its fraction exact
        let t = b.trunc();
        Some(a.cmp(&(t as i64)).then_with(|| 0.0.partial_cmp(&(b - t)).expect("finite")))
    }
}

/// Whether the scalar `x` fits `target` losslessly — the keep-vs-promote test for
/// clip / where / mask / assignment (e.g. `0.0` fits `int64`, `2.5` does not).
pub fn fits(target: DType, x: f64) -> bool {
    match target {
        DType::F64 | DType::F32 => true, // any float fits a float dtype (rounding)
        DType::I64 => i64::try_from_f64(x).is_some(),
        DType::I32 => i32::try_from_f64(x).is_some(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f64_element_semantics() {
        assert_eq!(f64::DTYPE, DType::F64);
        assert!(f64::NAN.is_nan_value() && !1.0_f64.is_nan_value());
        assert_eq!(2.5_f64.to_f64(), 2.5);
        assert_eq!(f64::try_from_f64(2.5), Some(2.5)); // f64 always fits
        assert_eq!(Numeric::checked_add(3.0_f64, 4.0), Some(7.0));
        assert_eq!(Numeric::checked_abs(-2.0_f64), Some(2.0));
    }

    #[test]
    fn i64_element_semantics() {
        assert_eq!(i64::DTYPE, DType::I64);
        assert!(!5_i64.is_nan_value());
        assert_eq!(5_i64.to_f64(), 5.0);
        assert_eq!(3_i32.to_f64(), 3.0);
        // lossless narrowing
        assert_eq!(i64::try_from_f64(5.0), Some(5));
        assert_eq!(i64::try_from_f64(2.5), None); // non-integral
        assert_eq!(i64::try_from_f64(f64::NAN), None); // NaN
        assert_eq!(i64::try_from_f64(1e30), None); // out of range
        assert_eq!(i64::try_from_f64(9.223372036854776e18), None); // 2^63, exclusive
        // checked: an overflowing result is None, never a wrap
        assert_eq!(Numeric::checked_add(i64::MAX, 1), None);
        assert_eq!(Numeric::checked_abs(i64::MIN), None);
        assert_eq!(Numeric::checked_mul(3_i64, 4), Some(12));
        assert_eq!(Numeric::checked_sub(7_i64, 10), Some(-3));
        assert!(matches!(overflow(DType::I64, "sum"), VolasError::Overflow(m) if m.starts_with("int64 overflow in sum")));
    }

    #[test]
    fn f32_i32_element_semantics() {
        // f32: NaN sentinel, lossless to_f64, always-fits try_from (rounding)
        assert_eq!(f32::DTYPE, DType::F32);
        assert!(f32::NAN.is_nan_value() && !1.5_f32.is_nan_value());
        assert_eq!(2.5_f32.to_f64(), 2.5);
        assert_eq!(f32::try_from_f64(2.5), Some(2.5_f32));
        assert_eq!(f32::try_from_f64(0.1).map(|x| x.is_finite()), Some(true)); // rounds, still fits
        assert_eq!(Numeric::checked_add(3.0_f32, 4.0), Some(7.0));
        assert_eq!(Numeric::checked_abs(-2.0_f32), Some(2.0));
        assert_eq!(f32::into_column(vec![1.0_f32]).dtype(), DType::F32);
        // i32: no missing, checked, range-checked try_from
        assert_eq!(i32::DTYPE, DType::I32);
        assert!(!5_i32.is_nan_value());
        assert_eq!(i32::try_from_f64(5.0), Some(5));
        assert_eq!(i32::try_from_f64(2.5), None); // non-integral
        assert_eq!(i32::try_from_f64(3e9), None); // out of i32 range
        assert_eq!(Numeric::checked_add(i32::MAX, 1), None); // never wraps
        assert_eq!(Numeric::checked_abs(i32::MIN), None);
        assert_eq!(Numeric::checked_sub(7_i32, 10), Some(-3));
        assert_eq!(Numeric::checked_mul(3_i32, 4), Some(12));
        assert_eq!(i32::into_column(vec![1_i32]).dtype(), DType::I32);
    }

    #[test]
    fn promotion_rules() {
        use DType::{Bool, F32, F64, I32, I64, Utf8};
        // same numeric dtype stays
        assert_eq!(binary_supertype(I64, I64), I64);
        assert_eq!(binary_supertype(F32, F32), F32);
        assert_eq!(binary_supertype(I32, I32), I32);
        // same kind widens
        assert_eq!(binary_supertype(F32, F64), F64);
        assert_eq!(binary_supertype(I32, I64), I64);
        // mixed int + float -> f64
        assert_eq!(binary_supertype(I64, F64), F64);
        assert_eq!(binary_supertype(I32, F32), F64);
        // bool counts as i32 (its arithmetic is special-cased elsewhere)
        assert_eq!(binary_supertype(Bool, I32), I32);
        assert_eq!(binary_supertype(Bool, I64), I64);
        assert_eq!(binary_supertype(I64, Utf8), F64); // non-numeric operand -> f64
        // value-based fits (clip / where / assign)
        assert!(fits(I64, 3.0) && !fits(I64, 2.5));
        assert!(fits(I32, 3.0) && !fits(I32, 1e20)); // out of i32 range
        assert!(fits(F64, 2.5) && fits(F32, 2.5)); // any float fits a float dtype
        assert!(!fits(Bool, 1.0));
    }

    #[test]
    fn exact_into_classifies_all_numeric_targets() {
        // Float -> integer: -0.0 -> 0, NaN -> InvalidCastValue, inf/range -> Overflow, fraction -> PrecisionLoss
        assert_eq!(exact_into(ExactValue::Float(5.0), ExactTarget::I64).unwrap().as_i64(), 5);
        assert_eq!(exact_into(ExactValue::Float(-0.0), ExactTarget::I64).unwrap().as_i64(), 0);
        assert_eq!(exact_into(ExactValue::Float(-0.0), ExactTarget::I32).unwrap().as_i32(), 0);
        assert_eq!(exact_into(ExactValue::Float(-0.0), ExactTarget::Unsigned { bits: 8 }).unwrap().as_i128(), 0);
        assert!(matches!(
            exact_into(ExactValue::Float(f64::INFINITY), ExactTarget::I64),
            Err(VolasError::Overflow(ref msg)) if msg == "inf is out of the int64 range"
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(f64::NEG_INFINITY), ExactTarget::I32),
            Err(VolasError::Overflow(ref msg)) if msg == "-inf is out of the int32 range"
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(1e20), ExactTarget::I64),
            Err(VolasError::Overflow(ref msg)) if msg == "100000000000000000000 is out of the int64 range"
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(f64::NAN), ExactTarget::I64),
            Err(VolasError::InvalidCastValue(ref msg)) if msg == "NaN is not exactly representable as int64"
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(2.5), ExactTarget::I64),
            Err(VolasError::PrecisionLoss(ref msg)) if msg == "2.5 is not exactly representable as int64"
        ));
        assert_eq!(exact_into(ExactValue::Float(-7.0), ExactTarget::I32).unwrap().as_i32(), -7);
        assert!(matches!(
            exact_into(ExactValue::Float(3e9), ExactTarget::I32),
            Err(VolasError::Overflow(ref msg)) if msg == "3000000000 is out of the int32 range"
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(f64::NAN), ExactTarget::I32),
            Err(VolasError::InvalidCastValue(ref msg)) if msg == "NaN is not exactly representable as int32"
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(2.5), ExactTarget::I32),
            Err(VolasError::PrecisionLoss(ref msg)) if msg == "2.5 is not exactly representable as int32"
        ));
        assert!(matches!(
            exact_into(ExactValue::Int(-1), ExactTarget::Unsigned { bits: 8 }),
            Err(VolasError::Overflow(ref msg)) if msg == "-1 is out of the uint8 range"
        ));

        // Integer -> float targets: width-specific exactness
        assert_eq!(exact_into(ExactValue::Int(1 << 11), ExactTarget::Float16).unwrap().as_f32(), 2048.0);
        assert!(matches!(
            exact_into(ExactValue::Int((1 << 11) + 1), ExactTarget::Float16),
            Err(VolasError::PrecisionLoss(ref msg)) if msg == "2049 is not exactly representable as float16"
        ));
        assert!(matches!(
            exact_into(ExactValue::Int(65_505), ExactTarget::Float16),
            Err(VolasError::Overflow(ref msg)) if msg == "65505 is out of the float16 range"
        ));
        assert_eq!(exact_into(ExactValue::Int(1 << 24), ExactTarget::F32).unwrap().as_f32(), 16_777_216.0);
        assert!(matches!(
            exact_into(ExactValue::Int((1 << 24) + 1), ExactTarget::F32),
            Err(VolasError::PrecisionLoss(ref msg)) if msg == "16777217 is not exactly representable as float32"
        ));
        assert_eq!(exact_into(ExactValue::Int(1 << 53), ExactTarget::F64).unwrap().as_f64(), 9_007_199_254_740_992.0);
        assert!(matches!(
            exact_into(ExactValue::Int((1 << 53) + 1), ExactTarget::F64),
            Err(VolasError::PrecisionLoss(ref msg)) if msg == "9007199254740993 is not exactly representable as float64"
        ));

        // Float -> narrower float: nearest rounding in range, overflow outside range
        assert_eq!(exact_into(ExactValue::Float(0.1), ExactTarget::F32).unwrap().as_f32(), 0.1_f32);
        assert!(matches!(
            exact_into(ExactValue::Float(1e300), ExactTarget::F32),
            Err(VolasError::Overflow(ref msg)) if *msg == format!("{} is out of the float32 range", 1e300_f64)
        ));
        assert!(matches!(
            exact_wide_int_overflow(ExactTarget::I64, &"1234567890123456789012345678901234567890"),
            VolasError::Overflow(ref msg) if msg == "1234567890123456789012345678901234567890 is out of the int64 range"
        ));
    }
}
