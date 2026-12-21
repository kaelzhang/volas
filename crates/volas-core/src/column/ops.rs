//! `Column` arithmetic, comparison, logical, and scalar helpers.

use super::*;

// Pick the IEEE operator before entering a column loop so the loop can inline it.
macro_rules! with_float_binop {
    ($op:expr, $apply:ident => $body:expr) => {
        match $op {
            BinOp::Add => {
                let $apply = std::ops::Add::add;
                $body
            }
            BinOp::Sub => {
                let $apply = std::ops::Sub::sub;
                $body
            }
            BinOp::Mul => {
                let $apply = std::ops::Mul::mul;
                $body
            }
        }
    };
}
pub(super) use with_float_binop;

pub(super) enum ArithmeticMode {
    Column { zero_divisor: bool },
    Float64,
}

pub(super) fn arithmetic_dtype(lhs: DType, rhs: DType, op: ArithOp, mode: ArithmeticMode) -> Option<DType> {
    let numeric = |d: DType| d.is_numeric() || d == DType::Bool;
    if !numeric(lhs) || !numeric(rhs) {
        return None;
    }
    let zero_divisor = match mode {
        ArithmeticMode::Column { zero_divisor } => zero_divisor,
        ArithmeticMode::Float64 => return Some(DType::F64),
    };
    if lhs == DType::Bool && rhs == DType::Bool {
        return match op {
            ArithOp::Bin(BinOp::Add | BinOp::Mul) => Some(DType::Bool),
            _ => None,
        };
    }
    let common = crate::numeric::binary_supertype(lhs, rhs);
    Some(match op {
        ArithOp::Bin(_) => common,
        ArithOp::FloorDiv if !zero_divisor && matches!(common, DType::I32 | DType::I64) => common,
        _ => DType::F64,
    })
}

/// Evaluate a scalar arithmetic pair in the float64 domain without allocating a column.
/// Boolean operands are 0 or 1. A missing operand yields float64 NA. A present
/// pair uses IEEE values and the same int64 precision gate as column arithmetic.
pub fn arith_f64(lhs: Scalar, rhs: Scalar, op: ArithOp) -> Result<Scalar> {
    let dtype = arithmetic_dtype(lhs.dtype(), rhs.dtype(), op, ArithmeticMode::Float64)
        .ok_or_else(|| VolasError::DType("arithmetic requires numeric or Boolean operands".into()))?;
    if matches!(lhs, Scalar::NA(_)) || matches!(rhs, Scalar::NA(_)) {
        return Ok(Scalar::NA(dtype));
    }
    let to_float = |value| match value {
        Scalar::F64(value) => Ok(value),
        Scalar::F32(value) => Ok(f64::from(value)),
        Scalar::I64(value) if in_f64_domain(value) => Ok(value as f64),
        Scalar::I64(value) => Err(outside_f64_domain(value, op.float_domain_name())),
        Scalar::I32(value) => Ok(f64::from(value)),
        Scalar::Bool(value) => Ok(f64::from(u8::from(value))),
        Scalar::NA(_) => unreachable!("missing operands were handled before conversion"),
    };
    let (x, y) = (to_float(lhs)?, to_float(rhs)?);
    Ok(Scalar::F64(match op {
        ArithOp::Bin(op) => with_float_binop!(op, apply => apply(x, y)),
        ArithOp::Div => std::ops::Div::div(x, y),
        ArithOp::FloorDiv => float_floordiv(x, y),
    }))
}

#[inline]
pub(super) fn float_floordiv(x: f64, y: f64) -> f64 {
    let quotient = x / y;
    let floor = quotient.floor();
    if quotient != floor { floor } else { floor_from_remainder(x, y, quotient) }
}

#[cold]
#[inline(never)]
fn floor_from_remainder(x: f64, y: f64, quotient: f64) -> f64 {
    if y == 0.0 {
        return quotient;
    }
    let rem = x % y;
    let mut divided = (x - rem) / y;
    if rem != 0.0 && (rem < 0.0) != (y < 0.0) {
        divided -= 1.0;
    }
    if divided == 0.0 {
        return 0.0_f64.copysign(quotient);
    }
    let floor = divided.floor();
    if divided - floor > 0.5 { floor + 1.0 } else { floor }
}

impl Scalar {
    /// The dtype the value is carried in.
    #[doc(hidden)]
    pub fn dtype(&self) -> DType {
        match self {
            Scalar::NA(dtype) => *dtype,
            Scalar::F64(_) => DType::F64,
            Scalar::F32(_) => DType::F32,
            Scalar::I64(_) => DType::I64,
            Scalar::I32(_) => DType::I32,
            Scalar::Bool(_) => DType::Bool,
        }
    }

    /// Whether this scalar fits `target` losslessly without changing its domain.
    #[doc(hidden)]
    pub fn fits_dtype(self, target: DType) -> bool {
        use crate::numeric::{exact_into, ExactTarget, ExactValue};
        match (self, target) {
            (Scalar::NA(_), _) => true,
            (Scalar::Bool(_), DType::Bool) => true,
            (Scalar::I32(_), DType::I32 | DType::I64 | DType::F64) => true,
            (Scalar::I32(v), DType::F32) => {
                exact_into(ExactValue::Int(i128::from(v)), ExactTarget::F32).is_ok()
            }
            (Scalar::I64(_), DType::I64) => true,
            (Scalar::I64(v), DType::I32) => i32::try_from(v).is_ok(),
            (Scalar::I64(v), DType::F32) => {
                exact_into(ExactValue::Int(i128::from(v)), ExactTarget::F32).is_ok()
            }
            (Scalar::I64(v), DType::F64) => {
                exact_into(ExactValue::Int(i128::from(v)), ExactTarget::F64).is_ok()
            }
            (Scalar::F32(_), DType::F32 | DType::F64) => true,
            (Scalar::F64(_), DType::F64) => true,
            (Scalar::F64(v), DType::F32) => v.is_nan() || f64::from(v as f32) == v,
            _ => false,
        }
    }
}

pub(super) struct BitwiseSlice<'a, T> {
    pub(super) values: &'a [T],
    pub(super) valid: &'a Validity,
}

impl<T: Copy> BitwiseSlice<'_, T> {
    pub(super) fn cell(&self, i: usize) -> Option<T> {
        self.valid.is_valid(i).then(|| self.values[i])
    }
}

pub(super) enum BitwiseOperand<'a> {
    Bool(BitwiseSlice<'a, bool>),
    I32(BitwiseSlice<'a, i32>),
    I64(BitwiseSlice<'a, i64>),
}

pub fn bitwise_dtype_error() -> VolasError {
    VolasError::DType("bitwise operands require boolean or integer dtype".into())
}

fn mixed_bitwise_dtype_error() -> VolasError {
    VolasError::DType(
        "cannot mix boolean and integer bitwise operands. To combine them, convert explicitly \
         with ints.astype(\"bool\") for truth or flags.astype(\"int32\") / flags.astype(\"int64\") \
         for bit operations"
            .into(),
    )
}

impl DType {
    /// The output dtype for bitwise operands. A unary operation or untyped
    /// missing scalar passes `None`.
    #[doc(hidden)]
    pub fn bitwise_output(self, rhs: Option<Self>) -> Result<Self> {
        use DType::{Bool, I32, I64};
        match (self, rhs.unwrap_or(self)) {
            (Bool, Bool) => Ok(Bool),
            (I32, I32) => Ok(I32),
            (I64, I32 | I64) | (I32, I64) => Ok(I64),
            (Bool, I32 | I64) | (I32 | I64, Bool) => Err(mixed_bitwise_dtype_error()),
            _ => Err(bitwise_dtype_error()),
        }
    }
}

/// Typed operands in column-first order. Each bitwise operator is commutative.
/// An absent right operand is an untyped missing scalar.
pub(super) enum BitwisePair<'a> {
    Bool(BitwiseSlice<'a, bool>, Option<BitwiseSlice<'a, bool>>),
    I32(BitwiseSlice<'a, i32>, Option<BitwiseSlice<'a, i32>>),
    I64(BitwiseSlice<'a, i64>, Option<BitwiseSlice<'a, i64>>),
    I32I64(BitwiseSlice<'a, i32>, BitwiseSlice<'a, i64>),
    I64I32(BitwiseSlice<'a, i64>, BitwiseSlice<'a, i32>),
}

impl<'a> BitwisePair<'a> {
    pub(super) fn checked(left: &'a Column, right: Option<&'a Column>) -> Result<Self> {
        use BitwiseOperand::{Bool, I32, I64};
        let left = left.checked_bitwise_operand()?;
        let right = right.map(Column::checked_bitwise_operand).transpose()?;
        Ok(match (left, right) {
            (Bool(l), Some(Bool(r))) => Self::Bool(l, Some(r)),
            (I32(l), Some(I32(r))) => Self::I32(l, Some(r)),
            (I64(l), Some(I64(r))) => Self::I64(l, Some(r)),
            (I32(l), Some(I64(r))) => Self::I32I64(l, r),
            (I64(l), Some(I32(r))) => Self::I64I32(l, r),
            (Bool(l), None) => Self::Bool(l, None),
            (I32(l), None) => Self::I32(l, None),
            (I64(l), None) => Self::I64(l, None),
            (Bool(_), Some(I32(_) | I64(_))) | (I32(_) | I64(_), Some(Bool(_))) => {
                return Err(mixed_bitwise_dtype_error());
            }
        })
    }
}

pub(super) fn integer_bitwise<T>(op: BoolOp, a: Option<T>, b: Option<T>) -> Option<T>
where
    T: std::ops::BitAnd<Output = T> + std::ops::BitOr<Output = T> + std::ops::BitXor<Output = T>,
{
    let (a, b) = (a?, b?);
    Some(match op {
        BoolOp::And => a & b,
        BoolOp::Or => a | b,
        BoolOp::Xor => a ^ b,
    })
}

impl Column {
    /// The single equal-length check every two-column operation calls before any
    /// element access.
    pub(crate) fn require_same_len(&self, other: &Column) -> Result<usize> {
        let (n, m) = (self.len(), other.len());
        if n == m {
            Ok(n)
        } else {
            Err(VolasError::Shape(format!(
                "operands have unequal lengths: {n} vs {m}"
            )))
        }
    }

    /// Error if this column is not numeric (`float` / `int` / `bool` — bool acts as 0/1).
    #[doc(hidden)]
    pub fn require_numeric(&self) -> Result<()> {
        if self.dtype().is_numeric() || matches!(self.data, ColumnValues::Bool(_)) {
            Ok(())
        } else {
            Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            )))
        }
    }

    /// Whether the values are monotonically non-decreasing (`increasing`) or
    /// non-increasing (pandas `is_monotonic_*`).
    #[doc(hidden)]
    pub fn is_monotonic(&self, increasing: bool) -> bool {
        let n = self.len();
        if self.has_missing() || self.has_nan() {
            return false;
        }
        if n < 2 {
            return true;
        }
        let op = if increasing { CmpOp::Ge } else { CmpOp::Le };
        (1..n).all(|i| op.matches(self.cmp_at(i, i - 1)))
    }

    pub(super) fn checked_bitwise_operand(&self) -> Result<BitwiseOperand<'_>> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::Bool(values) => Ok(BitwiseOperand::Bool(BitwiseSlice { values: values.as_slice(), valid })),
            ColumnValues::I32(values) => Ok(BitwiseOperand::I32(BitwiseSlice { values: values.as_slice(), valid })),
            ColumnValues::I64(values) => Ok(BitwiseOperand::I64(BitwiseSlice { values: values.as_slice(), valid })),
            _ => Err(bitwise_dtype_error()),
        }
    }

    /// The truth value of element `i`, or `None` when it is missing.
    #[doc(hidden)]
    pub fn truth_at(&self, i: usize) -> Option<bool> {
        if !self.is_valid(i) {
            return None;
        }
        Some(match &self.data {
            ColumnValues::Bool(v) => v[i],
            ColumnValues::Str(v) => !v.get(i).is_empty(),
            ColumnValues::F64(v) => super::truth_of_f64(v[i]),
            ColumnValues::F32(v) => super::truth_of_f32(v[i]),
            _ => super::truth_of_i64(self.get_i64(i)),
        })
    }
}
