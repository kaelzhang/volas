//! `Column` arithmetic, comparison, logical, and reduction operations.

use super::*;

#[inline]
pub(super) fn float_floordiv(x: f64, y: f64) -> f64 {
    let quotient = x / y;
    let floor = quotient.floor();
    if quotient != floor { floor } else { floor_from_remainder(x, y, quotient) }
}

// Keep one batch kernel for both borrowed and converted operands.
#[inline(never)]
pub(super) fn float_floordiv_slice(a: &[f64], b: &[f64]) -> Vec<f64> {
    const BLOCK: usize = 16;
    if a.len() < BLOCK {
        return float_output(a, b, float_floordiv);
    }
    let mut out = vec![0.0; a.len()];
    for ((xs, ys), floors) in a.chunks(BLOCK).zip(b.chunks(BLOCK)).zip(out.chunks_mut(BLOCK)) {
        let mut boundary = false;
        for ((&x, &y), floor) in xs.iter().zip(ys).zip(&mut *floors) {
            let quotient = x / y;
            *floor = quotient.floor();
            // An ordinary quotient can cross an integer boundary only if it
            // rounded to that integer. Reduce across the block without branching.
            boundary |= quotient == *floor;
        }
        if boundary {
            repair_float_floordiv(xs, ys, floors);
        }
    }
    out
}

#[cold]
#[inline(never)]
fn repair_float_floordiv(xs: &[f64], ys: &[f64], floors: &mut [f64]) {
    for ((&x, &y), floor) in xs.iter().zip(ys).zip(floors) {
        if x / y == *floor {
            *floor = floor_from_remainder(x, y, *floor);
        }
    }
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
    // The remainder makes the exact intermediate quotient integral. Round
    // away its last-bit error before returning it.
    let floor = divided.floor();
    if divided - floor > 0.5 { floor + 1.0 } else { floor }
}

impl Scalar {
    /// The dtype the value is carried in.
    pub fn dtype(&self) -> DType {
        match self {
            Scalar::F64(_) => DType::F64,
            Scalar::F32(_) => DType::F32,
            Scalar::I64(_) => DType::I64,
            Scalar::I32(_) => DType::I32,
            Scalar::Bool(_) => DType::Bool,
        }
    }
}

pub(super) struct BitwiseSlice<'a, T> {
    values: &'a [T],
    valid: &'a Validity,
}

impl<T: Copy> BitwiseSlice<'_, T> {
    fn cell(&self, i: usize) -> Option<T> {
        self.valid.is_valid(i).then(|| self.values[i])
    }
}

pub(super) enum BitwiseOperand<'a> {
    Bool(BitwiseSlice<'a, bool>),
    I32(BitwiseSlice<'a, i32>),
    I64(BitwiseSlice<'a, i64>),
}

fn bitwise_dtype_error() -> VolasError {
    VolasError::DType("bitwise operands require boolean or integer dtype".into())
}

fn mixed_bitwise_dtype_error() -> VolasError {
    VolasError::DType(
        "cannot mix boolean and integer bitwise operands. To combine them, convert explicitly \
         with ints.astype(\"bool\") for truth or flags.astype(\"int32\") / flags.astype(\"int64\") \
         for bit operations".into(),
    )
}

impl DType {
    /// The output dtype for bitwise operands. A unary operation or untyped
    /// missing scalar passes `None`.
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

    /// Apply a checked bitwise operation inside its admitted output plan.
    pub(super) fn apply(self, op: BoolOp, rows: usize, scalar: bool) -> Result<Column> {
        match self {
            Self::Bool(l, r) => Ok(Column::bool_from_options(bitwise_cells(l, r, rows, scalar, move |a, b| {
                match (op, a, b) {
                    (BoolOp::And, Some(false), _) | (BoolOp::And, _, Some(false)) => Some(false),
                    (BoolOp::Or, Some(true), _) | (BoolOp::Or, _, Some(true)) => Some(true),
                    (BoolOp::And, Some(a), Some(b)) => Some(a && b),
                    (BoolOp::Or, Some(a), Some(b)) => Some(a || b),
                    (BoolOp::Xor, Some(a), Some(b)) => Some(a ^ b),
                    _ => None,
                }
            }))),
            Self::I32(l, r) => i32_bitwise_column(rows, bitwise_cells(l, r, rows, scalar, move |a, b| {
                integer_bitwise(op, a, b)
            })),
            Self::I64(l, r) => Ok(Column::i64_from_options(bitwise_cells(l, r, rows, scalar, move |a, b| {
                integer_bitwise(op, a, b)
            }))),
            Self::I32I64(l, r) => Ok(Column::i64_from_options(bitwise_cells(l, Some(r), rows, scalar, move |a, b| {
                integer_bitwise(op, a.map(i64::from), b)
            }))),
            Self::I64I32(l, r) => Ok(Column::i64_from_options(bitwise_cells(l, Some(r), rows, scalar, move |a, b| {
                integer_bitwise(op, a, b.map(i64::from))
            }))),
        }
    }
}

fn bitwise_cells<'a, L: Copy + 'a, R: Copy + 'a, T: 'a>(
    left: BitwiseSlice<'a, L>, right: Option<BitwiseSlice<'a, R>>, rows: usize, scalar: bool,
    apply: impl Fn(Option<L>, Option<R>) -> Option<T> + 'a,
) -> impl Iterator<Item = Option<T>> + 'a {
    (0..rows).map(move |i| {
        let j = if scalar { 0 } else { i };
        apply(left.cell(i), right.as_ref().and_then(|right| right.cell(j)))
    })
}

fn integer_bitwise<T>(op: BoolOp, a: Option<T>, b: Option<T>) -> Option<T>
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

/// Collect narrow integer values and their presence flags in one pass.
fn i32_bitwise_column(rows: usize, cells: impl Iterator<Item = Option<i32>>) -> Result<Column> {
    let mut values = Vec::with_capacity(rows);
    let mut present = Vec::with_capacity(rows);
    for cell in cells {
        present.push(cell.is_some());
        values.push(cell.unwrap_or_default());
    }
    let valid = Validity::from_valid_iter(rows, present)?;
    Ok(Column::i32_masked(values, valid))
}

impl Column {
    /// The single equal-length check every two-column operation calls before any
    /// element access: returns the shared length, or a [`VolasError::Shape`] when
    /// the operands differ — never a truncated result, a panic, or an
    /// out-of-bounds read.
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

    /// Error if this column is not numeric (`float` / `int` / `bool` — bool acts as
    /// 0/1). The guard for the numeric-only operations (arithmetic, reductions): a
    /// `Str` / `Datetime` column would funnel through `to_f64_vec` to `NaN` (str) or
    /// a quantized epoch (datetime), which the API contract forbids as a silent
    /// lossy conversion.
    pub fn require_numeric(&self) -> Result<()> {
        if self.dtype().is_numeric() || matches!(self, Column { data: ColumnData::Bool(..) }) {
            Ok(())
        } else {
            Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            )))
        }
    }

    /// The arithmetic behind [`Column::binary`] / [`Column::div`] /
    /// [`Column::floordiv`], run inside its admitted plan. A cell operand is read
    /// once per row in place; it is never repeated into a row-sized column.
    pub(super) fn arith_kernel(&self, rhs: Operand<'_>, op: ArithOp, zero_divisor: bool) -> Result<Column> {
        let pair = Pair::of(self, rhs);
        let (left, right) = (pair.left, pair.right);
        if op == ArithOp::FloorDiv {
            if let (ColumnData::F64(a), ColumnData::F64(b)) = (&left.data, &right.data) {
                return Ok(Column::f64(pair.floats(a, b, float_floordiv_slice, float_floordiv)));
            }
        }
        left.require_numeric()?;
        right.require_numeric()?;
        let both_bool = matches!((&left.data, &right.data), (ColumnData::Bool(..), ColumnData::Bool(..)));
        match op {
            ArithOp::Bin(op) => pair.binary(op, both_bool),
            ArithOp::Div => pair.div(both_bool),
            ArithOp::FloorDiv => pair.floordiv(both_bool, zero_divisor),
        }
    }

    /// The comparison behind [`Column::compare`], run inside its admitted plan.
    pub(super) fn compare_kernel(&self, rhs: Operand<'_>, op: CmpOp) -> Result<Column> {
        let pair = Pair::of(self, rhs);
        match (&pair.left.data, &pair.right.data, pair.cell) {
            (ColumnData::F64(a), ColumnData::F64(b), None) => Ok(Column::bool(compare_floats(a, b, op))),
            (ColumnData::F32(a), ColumnData::F32(b), None) => Ok(Column::bool(compare_floats(a, b, op))),
            (ColumnData::F64(a), ColumnData::F64(b), Some(CellSide::Right)) => Ok(Column::bool(compare_float_cell(a, b[0], op))),
            (ColumnData::F32(a), ColumnData::F32(b), Some(CellSide::Right)) => Ok(Column::bool(compare_float_cell(a, b[0], op))),
            _ => pair.map_order_rows(|o| op.matches_optional(o)).map(Column::bool),
        }
    }

    /// Element-wise comparison of a `Str` column against one scalar `&str`,
    /// without broadcasting the scalar across rows; the mask is admitted first.
    pub fn compare_str_scalar(&self, target: &str, op: CmpOp) -> Result<Column> {
        let Column { data: ColumnData::Str(a, av) } = self else {
            return Err(VolasError::DType(format!(
                "cannot compare a {} column with a str scalar",
                self.dtype()
            )));
        };
        let n = a.len();
        self.admitted(ColumnOp::Compare, &mut crate::MemoryBudget::host_default(), |_| {
            Ok(Column::bool(mapped_orders(n, &|o| op.matches_optional(o), |i| {
                // SAFETY: `i < n == a.len()`.
                av.is_valid(i).then(|| unsafe { a.get_unchecked(i).cmp(target) })
            })))
        })
    }

    /// The exact order of `self[i]` against `other[i]` for every row, `None` where
    /// either side is missing — the one comparison owner: `str` lexically,
    /// `datetime` by instant, `bool` with `false < true`, and numeric (or bool vs
    /// numeric) pairs EXACTLY: two integer-like sides as `i64`, an
    /// integer against a float by exact order (no float64 round trip, so
    /// `2^53 + 1 > 2^53`), float against float by value. [`compare`](Self::compare)
    /// maps it to IEEE booleans; a directive comparison keeps `None` as a missing
    /// truth. Two incompatible kinds are a [`VolasError::DType`];
    /// unequal lengths a [`VolasError::Shape`].
    pub fn order_rows(&self, other: &Column) -> Result<Vec<Option<Ordering>>> {
        Pair::of(self, Operand::Column(other)).map_order_rows(|o| o)
    }

    /// A column of per-column reduction results (a DataFrame `sum` / `min` / …),
    /// each part `(dtype it contributes, value)`. The column's dtype is the
    /// supertype of the parts (all int64 → int64, int32 → int32, all bool → bool, any float →
    /// float), and every value converts to it losslessly: an
    /// integer past the float's exact range raises rather than rounding. A `NaN`
    /// value (an all-missing reduction) becomes the target's missing cell.
    pub fn from_scalars(parts: &[(DType, Scalar)]) -> Result<Column> {
        let target = if !parts.is_empty() && parts.iter().all(|p| p.0 == DType::Bool) {
            DType::Bool // bool min / max stay bool (pandas)
        } else {
            parts.iter().map(|p| p.0).reduce(binary_supertype).unwrap_or(DType::F64)
        };
        let mut out = Column::na_of(target, 0)?;
        for &(_, s) in parts {
            let cell = match s {
                Scalar::F64(x) if x.is_nan() => Column::na_of(target, 1)?,
                Scalar::F64(x) => Column::f64(vec![x]),
                Scalar::F32(x) => Column::f32(vec![x]),
                Scalar::I64(x) => Column::i64(vec![x]),
                Scalar::I32(x) => Column::i32(vec![x]),
                Scalar::Bool(b) => Column::bool(vec![b]),
            };
            out.append(&cell.convert_lossless(target)?)?;
        }
        Ok(out)
    }

    /// The cells of `parts`, one after another, as one column (a DataFrame reduction
    /// over every cell, pandas `axis=None`): of their one dtype when they share it,
    /// else of their supertype. Each conversion must be lossless, including
    /// integers converted to float. No parts make an empty float64 column.
    pub fn concat(parts: &[&Column]) -> Result<Column> {
        let total_rows = parts
            .iter()
            .try_fold(0usize, |acc, part| acc.checked_add(part.len()))
            .ok_or_else(|| crate::materialization::reservation_error(parts.len(), "concatenated column bytes"))?;
        let segments: Vec<super::join::ColumnSegment<'_>> = parts
            .iter()
            .map(|part| super::join::ColumnSegment::Slice(part, 0..part.len()))
            .collect();
        let join_plan = Column::plan_join_segments(&segments, DType::F64)?;
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "concatenated column bytes",
            total_rows,
            join_plan.buffer_kind(),
        );
        let mut admitted = plan.admit(&mut budget)?;
        let out = Column::join_segments_admitted(&segments, join_plan, &mut admitted, slot)?;
        admitted.finish();
        Ok(out)
    }

    /// Whether the values are monotonically non-decreasing (`increasing`) or
    /// non-increasing (pandas `is_monotonic_*`), by each dtype's own order through
    /// [`compare`](Self::compare) — exact for int64, lexical for str, by instant for
    /// datetime. Any missing cell makes it false (pandas).
    pub fn is_monotonic(&self, increasing: bool) -> bool {
        let n = self.len();
        if self.has_missing() {
            return false;
        }
        if n < 2 {
            return true;
        }
        let op = if increasing { CmpOp::Ge } else { CmpOp::Le };
        (1..n).all(|i| op.matches(self.cmp_at(i, i - 1)))
    }

    /// Check the dtype used by bitwise operations and single-cell truth.
    pub fn require_bitwise_dtype(&self) -> Result<()> {
        self.dtype().bitwise_output(None).map(|_| ())
    }

    pub(super) fn checked_bitwise_operand(&self) -> Result<BitwiseOperand<'_>> {
        match &self.data {
            ColumnData::Bool(values, valid) => Ok(BitwiseOperand::Bool(BitwiseSlice { values: values.as_slice(), valid })),
            ColumnData::I32(values, valid) => Ok(BitwiseOperand::I32(BitwiseSlice { values: values.as_slice(), valid })),
            ColumnData::I64(values, valid) => Ok(BitwiseOperand::I64(BitwiseSlice { values: values.as_slice(), valid })),
            _ => Err(bitwise_dtype_error()),
        }
    }

    /// Complement a checked boolean or integer column, carrying its validity.
    pub(super) fn not_kernel(operand: BitwiseOperand<'_>) -> Result<Column> {
        match operand {
            BitwiseOperand::Bool(v) => Ok(Column::bool_from_options(
                (0..v.values.len()).map(|i| v.cell(i).map(|cell| !cell)),
            )),
            BitwiseOperand::I32(v) => i32_bitwise_column(
                v.values.len(), (0..v.values.len()).map(|i| v.cell(i).map(|cell| !cell)),
            ),
            BitwiseOperand::I64(v) => Ok(Column::i64_from_options(
                (0..v.values.len()).map(|i| v.cell(i).map(|cell| !cell)),
            )),
        }
    }

    /// The truth value of element `i`, or `None` when it is missing — the one
    /// validity-aware boolean conversion behind `bool()` of a one-element
    /// Series, masks and `any` / `all`. A bool reads its
    /// value, a number `x != 0`, a str `!s.is_empty()`, a datetime `ns != 0`
    /// (Python truthiness); a missing cell (NaN / NA / NaT) is never read as a
    /// value, whatever payload it carries.
    pub fn truth_at(&self, i: usize) -> Option<bool> {
        if !self.is_valid(i) {
            return None;
        }
        Some(match self {
            Column { data: ColumnData::Bool(v, _) } => v[i],
            Column { data: ColumnData::Str(v, _) } => !v.get(i).is_empty(),
            other => other.get_f64(i) != 0.0,
        })
    }

    /// Sum, dtype-preserving (pandas): a float column -> float, int/bool -> i64
    /// (bool counts trues). Computed natively (i64 in i64, exact past 2^53) and
    /// checked: an int64 overflow is an error.
    pub fn sum(&self) -> Result<Scalar> {
        Ok(match self {
            Column { data: ColumnData::F64(v) } => Scalar::F64(stats::sum(v.as_slice())?),
            Column { data: ColumnData::F32(v) } => Scalar::F32(stats::sum(v.as_slice())?),
            Column { data: ColumnData::I64(v, val) } => Scalar::I64(sum_valid(v, val)?),
            // int32 / bool sum promotes to int64 (pandas / numpy accumulator)
            Column { data: ColumnData::I32(v, val) } => Scalar::I64(sum_valid(&widen_i64(v), val)?),
            Column { data: ColumnData::Bool(v, val) } => Scalar::I64(sum_valid(&widen_i64(v), val)?),
            other => Scalar::F64(stats::sum(&other.project_f64_vec())?),
        })
    }

    /// Product, dtype-preserving (float -> float, int/bool -> i64), checked like
    /// [`sum`](Self::sum).
    pub fn prod(&self) -> Result<Scalar> {
        Ok(match self {
            Column { data: ColumnData::F64(v) } => Scalar::F64(stats::prod(v.as_slice())?),
            Column { data: ColumnData::F32(v) } => Scalar::F32(stats::prod(v.as_slice())?),
            Column { data: ColumnData::I64(v, val) } => Scalar::I64(prod_valid(v, val)?),
            Column { data: ColumnData::I32(v, val) } => Scalar::I64(prod_valid(&widen_i64(v), val)?),
            Column { data: ColumnData::Bool(v, val) } => Scalar::I64(prod_valid(&widen_i64(v), val)?),
            other => Scalar::F64(stats::prod(&other.project_f64_vec())?),
        })
    }

    /// Minimum (`want_max = false`) / maximum, dtype-preserving (float -> float,
    /// int -> i64, bool -> bool). Empty / all-missing -> `F64(NaN)`.
    pub fn extreme(&self, want_max: bool) -> Scalar {
        match self {
            Column { data: ColumnData::I64(v, val) } => match extreme_valid(v, val, want_max) {
                Some(x) => Scalar::I64(x),
                None => Scalar::F64(f64::NAN),
            },
            Column { data: ColumnData::I32(v, val) } => match extreme_valid(v, val, want_max) {
                Some(x) => Scalar::I32(x),
                None => Scalar::F64(f64::NAN),
            },
            Column { data: ColumnData::F32(v) } => {
                Scalar::F32(stats::extreme(v.as_slice(), want_max).unwrap_or(f32::NAN))
            }
            Column { data: ColumnData::Bool(v, val) } => {
                // min = all (AND) / max = any (OR), over present values; none -> NaN
                let present = |i: usize| val.is_valid(i);
                if !(0..v.len()).any(present) {
                    Scalar::F64(f64::NAN)
                } else if want_max {
                    Scalar::Bool((0..v.len()).any(|i| present(i) && v[i]))
                } else {
                    Scalar::Bool((0..v.len()).all(|i| !present(i) || v[i]))
                }
            }
            Column { data: ColumnData::F64(v) } => {
                Scalar::F64(stats::extreme(v.as_slice(), want_max).unwrap_or(f64::NAN))
            }
            other => Scalar::F64(stats::extreme(&other.project_f64_vec(), want_max).unwrap_or(f64::NAN)),
        }
    }
}


/// Keep both closures statically dispatched so homogeneous comparisons can
/// vectorize, without an indirect call per cell or an intermediate order vector.
#[inline]
pub(super) fn mapped_orders<T>(
    n: usize,
    map: &impl Fn(Option<Ordering>) -> T,
    key: impl Fn(usize) -> Option<Ordering>,
) -> Vec<T> {
    (0..n).map(key).map(map).collect()
}

/// Native IEEE predicates for homogeneous floats. Select the operator once and
/// write the bools directly, without computing a three-way order per value.
/// The caller has checked the slice lengths.
fn compare_floats<T: PartialOrd>(a: &[T], b: &[T], op: CmpOp) -> Vec<bool> {
    let pairs = || a.iter().zip(b);
    match op {
        CmpOp::Eq => pairs().map(|(x, y)| x == y).collect(),
        CmpOp::Ne => pairs().map(|(x, y)| x != y).collect(),
        CmpOp::Lt => pairs().map(|(x, y)| x < y).collect(),
        CmpOp::Le => pairs().map(|(x, y)| x <= y).collect(),
        CmpOp::Gt => pairs().map(|(x, y)| x > y).collect(),
        CmpOp::Ge => pairs().map(|(x, y)| x >= y).collect(),
    }
}

/// [`compare_floats`] of every row against one cell `y`.
fn compare_float_cell<T: PartialOrd + Copy>(a: &[T], y: T, op: CmpOp) -> Vec<bool> {
    let rows = || a.iter();
    match op {
        CmpOp::Eq => rows().map(|&x| x == y).collect(),
        CmpOp::Ne => rows().map(|&x| x != y).collect(),
        CmpOp::Lt => rows().map(|&x| x < y).collect(),
        CmpOp::Le => rows().map(|&x| x <= y).collect(),
        CmpOp::Gt => rows().map(|&x| x > y).collect(),
        CmpOp::Ge => rows().map(|&x| x >= y).collect(),
    }
}
