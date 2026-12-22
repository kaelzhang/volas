//! Scalar negation and `ClipBound` validation helpers for `Column` transforms.

use super::*;

mod interpolate;

/// Negate a scalar without allocating a column. Floats and integers keep their
/// dtype, and Boolean operands use int64 0 or 1. Missing values keep the result
/// dtype. The minimum signed integer raises an overflow at its native width.
pub fn neg_numeric(value: Scalar) -> Result<Scalar> {
    match value {
        Scalar::F64(x) => Ok(Scalar::F64(-x)),
        Scalar::F32(x) => Ok(Scalar::F32(-x)),
        Scalar::I64(x) => checked_negation(x.checked_neg()).map(Scalar::I64),
        Scalar::I32(x) => checked_negation(x.checked_neg()).map(Scalar::I32),
        Scalar::Bool(x) => Ok(Scalar::I64(-i64::from(x))),
        Scalar::NA(DType::Bool) => Ok(Scalar::NA(DType::I64)),
        Scalar::NA(dtype) if dtype.is_numeric() => Ok(value),
        Scalar::NA(dtype) => Err(VolasError::DType(format!("cannot negate a {dtype} scalar"))),
    }
}

#[inline]
pub(super) fn checked_negation<T: Numeric>(value: Option<T>) -> Result<T> {
    value.ok_or_else(|| overflow(T::DTYPE, "neg"))
}

impl ClipBound {
    pub(crate) fn is_nan(self) -> bool {
        matches!(self, Self::Float(x) | Self::WideInteger(x) if x.is_nan())
    }

    fn compare(self, other: Self) -> Option<std::cmp::Ordering> {
        match (self, other) {
            (Self::Integer(a), Self::Integer(b)) => Some(a.cmp(&b)),
            (Self::Integer(a), Self::Float(b) | Self::WideInteger(b)) => cmp_i64_f64(a, b),
            (Self::Float(a) | Self::WideInteger(a), Self::Integer(b)) => {
                cmp_i64_f64(b, a).map(std::cmp::Ordering::reverse)
            }
            (Self::Float(a) | Self::WideInteger(a), Self::Float(b) | Self::WideInteger(b)) => {
                a.partial_cmp(&b)
            }
        }
    }

    pub(super) fn integer(self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(i),
            Self::Float(x) if fits(DType::I64, x) => Some(x as i64),
            _ => None,
        }
    }

    pub(super) fn float(self) -> Result<f64> {
        match self {
            Self::Integer(i) => exact_into(ExactValue::Int(i128::from(i)), ExactTarget::F64)
                .map(ExactConverted::as_f64),
            Self::Float(x) | Self::WideInteger(x) => Ok(x),
        }
    }

    fn fits_dtype(self, dtype: DType) -> bool {
        if self.is_nan() {
            return true;
        }
        match dtype {
            DType::Bool => matches!(self.integer(), Some(0 | 1)),
            DType::I32 => self.integer().is_some_and(|i| i32::try_from(i).is_ok()),
            DType::I64 => self.integer().is_some(),
            DType::F32 => match self {
                Self::Integer(i) => exact_into(ExactValue::Int(i128::from(i)), ExactTarget::F32).is_ok(),
                Self::Float(x) => exact_into(ExactValue::Float(x), ExactTarget::F32).is_ok(),
                Self::WideInteger(x) => x as f32 as f64 == x,
            },
            _ => true,
        }
    }

    /// The admitted output dtype for clipping, or `None` for text and datetime.
    pub fn output_dtype(dtype: DType, lower: Option<Self>, upper: Option<Self>) -> Option<DType> {
        match dtype {
            DType::Utf8 | DType::Datetime => None,
            _ if lower.into_iter().chain(upper).all(|b| b.fits_dtype(dtype)) => Some(dtype),
            _ => Some(DType::F64),
        }
    }

    /// Validate the interval even when there will be no columns to clip.
    pub fn validate_interval(lower: Option<Self>, upper: Option<Self>) -> Result<()> {
        if let (Some(lo), Some(hi)) = (lower, upper) {
            if lo.compare(hi) == Some(std::cmp::Ordering::Greater) {
                return Err(VolasError::Value(format!("clip lower ({lo}) must be <= upper ({hi})")));
            }
        }
        Ok(())
    }
}
