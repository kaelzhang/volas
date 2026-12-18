//! `Column` arithmetic, comparison, logical, and reduction operations.

use super::*;
use crate::materialization::{AdmittedBatch, AdmittedVec, BudgetScope};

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

impl Column {
    /// Layout of the new value buffer and validity storage needed to scatter.
    pub(crate) fn scatter_staging_bytes(&self, from: usize, missing: bool) -> Result<(u128, u128)> {
        let values = self.scatter_value_growth_bytes(from)?;
        let mut validity = self.validity.scatter_growth_bytes(self.len(), from, missing)?;
        if validity != 0 {
            validity = self.validity.scatter_growth_bytes_after_clone(self.len(), from, missing)?;
        }
        Ok((values, validity))
    }

    pub(crate) fn stage_cell_scatter_in(
        &self, from: usize, missing: bool, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<(Option<Column>, Option<Validity>)> {
        let workspace = scope.workspace("staged cell values");
        self.stage_cell_scatter_workspace(from, missing, &workspace)
    }

    pub(crate) fn stage_cell_scatter_workspace(
        &self, from: usize, missing: bool, workspace: &crate::materialization::AdmittedWorkspace,
    ) -> Result<(Option<Column>, Option<Validity>)> {
        fn copy<T: crate::Element>(
            values: &Buffer<T>, workspace: &crate::materialization::AdmittedWorkspace,
        ) -> Result<Buffer<T>> {
            let mut output = workspace.vec(values.len())?;
            output.try_extend_from_slice(values, workspace)?;
            Buffer::from_admitted(output, workspace)
        }
        let (values, validity) = self.scatter_staging_bytes(from, missing)?;
        let data = if values == 0 {
            None
        } else {
            let data = match &self.data {
                ColumnValues::F64(v) => ColumnValues::F64(copy(v, workspace)?),
                ColumnValues::F32(v) => ColumnValues::F32(copy(v, workspace)?),
                ColumnValues::I64(v) => ColumnValues::I64(copy(v, workspace)?),
                ColumnValues::I32(v) => ColumnValues::I32(copy(v, workspace)?),
                ColumnValues::Bool(v) => ColumnValues::Bool(copy(v, workspace)?),
                ColumnValues::Datetime(v) => ColumnValues::Datetime(copy(v, workspace)?),
                ColumnValues::Str(_) => unreachable!("fixed-width scatter"),
            };
            Some(Column { data, validity: Validity::dense() })
        };
        let validity = if validity == 0 {
            None
        } else {
            Some(Validity::from_flags_workspace_with(
                (0..self.len()).map(|row| self.is_valid_in_bounds(row)),
                true,
                workspace,
            )?)
        };
        Ok((data, validity))
    }

    pub(crate) fn install_fixed_scatter(&mut self, (data, validity): (Option<Column>, Option<Validity>)) {
        if let Some(staged) = data {
            self.data = staged.data;
        }
        if let Some(staged) = validity {
            self.validity = staged;
        } else {
            self.validity.install_staged(None);
        }
    }

    /// Prepare all replacement storage on the operation's workspace and then
    /// overwrite the in-bounds prefix of a cached tail.
    pub(crate) fn write_tail_in_budget(&mut self, from: usize, src: &Column, budget: &MemoryBudget) -> Result<()> {
        let len = self.len();
        crate::bounds::check_start(from, len, "column write start")?;
        if self.dtype() != src.dtype() {
            return Err(VolasError::DType(format!(
                "cannot write {} rows into a {} column", src.dtype(), self.dtype(),
            )));
        }
        let count = src.len().min(len - from);
        if count == 0 {
            return Ok(());
        }
        let end = from + count;
        let final_valid = |row: usize| {
            if (from..end).contains(&row) {
                src.is_valid(row - from)
            } else {
                self.is_valid_in_bounds(row)
            }
        };

        if let (ColumnValues::Str(old), ColumnValues::Str(tail)) = (&self.data, &src.data) {
            let role = "cached string scatter";
            let payload = old.slice_payload_bytes(0, len) - old.slice_payload_bytes(from, end)
                + tail.slice_payload_bytes(0, count);
            let payload_len = usize::try_from(payload)
                .map_err(|_| crate::materialization::capacity_overflow(role))?;
            let ws = budget.workspace(role);
            let off_ws = ws.with_role("string offsets");
            let off_cap = len.checked_add(1)
                .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
            let mut offsets = off_ws.vec::<i64>(off_cap)?;
            offsets.try_push(0, &off_ws)?;
            let mut data = ws.vec::<u8>(payload_len)?;
            for row in 0..len {
                let text = if (from..end).contains(&row) { tail.get(row - from) } else { old.get(row) };
                data.try_extend_from_slice(text.as_bytes(), &ws)?;
                let offset = i64::try_from(data.len())
                    .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                offsets.try_push(offset, &off_ws)?;
            }
            let text = StrBuffer::from_admitted_parts(offsets, data, &ws)?;
            let validity = Validity::from_flags_workspace((0..len).map(final_valid), &ws)?;
            self.data = ColumnValues::Str(text);
            self.validity = validity;
            return Ok(());
        } else {
            let role = "column write bytes";
            let (values_bytes, validity_bytes) = self.scatter_staging_bytes(from, src.has_missing())?;
            let ws = budget.workspace(role);
            fn copy_ws<T: crate::Element>(
                values: &Buffer<T>, ws: &crate::materialization::AdmittedWorkspace,
            ) -> Result<Buffer<T>> {
                let mut out = ws.vec(values.len())?;
                out.try_extend_from_slice(values, ws)?;
                Buffer::from_admitted(out, ws)
            }
            let staged_data = if values_bytes != 0 {
                Some(match &self.data {
                    ColumnValues::F64(v) => ColumnValues::F64(copy_ws(v, &ws)?),
                    ColumnValues::F32(v) => ColumnValues::F32(copy_ws(v, &ws)?),
                    ColumnValues::I64(v) => ColumnValues::I64(copy_ws(v, &ws)?),
                    ColumnValues::I32(v) => ColumnValues::I32(copy_ws(v, &ws)?),
                    ColumnValues::Bool(v) => ColumnValues::Bool(copy_ws(v, &ws)?),
                    ColumnValues::Datetime(v) => ColumnValues::Datetime(copy_ws(v, &ws)?),
                    ColumnValues::Str(_) => unreachable!("fixed-width scatter"),
                })
            } else {
                None
            };
            let staged_validity = if validity_bytes != 0 {
                Some(Validity::from_flags_workspace((0..len).map(final_valid), &ws)?)
            } else {
                None
            };
            if let Some(data) = staged_data {
                self.data = data;
            }
            macro_rules! copy_tail {
                ($($variant:ident),+) => {
                    match (&mut self.data, &src.data) {
                        $((ColumnValues::$variant(dst), ColumnValues::$variant(src)) => {
                            dst.tail_mut(from)[..count].copy_from_slice(&src[..count]);
                        })+
                        _ => unreachable!("tail dtype checked before preparation"),
                    }
                };
            }
            copy_tail!(F64, F32, Datetime, I64, I32, Bool);
            if let Some(validity) = staged_validity {
                self.validity = validity;
                return Ok(());
            }
        }
        for row in 0..count {
            self.validity.set_in_bounds(from + row, len, src.is_valid_in_bounds(row));
        }
        self.validity.finish_growth();
        Ok(())
    }
}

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

// Keep one batch kernel for both borrowed and converted operands.
#[inline(never)]
pub(super) fn float_floordiv_slice_in_batch(
    a: &[f64],
    b: &[f64],
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<f64>> {
    const BLOCK: usize = 16;
    if a.len() < BLOCK {
        return super::pair::float_output_in_batch(a, b, float_floordiv, batch);
    }
    let mut out_buf = batch.take_vec::<f64>(a.len(), "floordiv values")?;
    for _ in 0..a.len() {
        out_buf.push_reserved(0.0);
    }
    let out = out_buf.as_mut_slice();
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
    Ok(out_buf)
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

pub fn bitwise_dtype_error() -> VolasError {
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

    /// Apply a checked bitwise operation inside its admitted output plan.
    pub(super) fn apply(
        self,
        op: BoolOp,
        rows: usize,
        scalar: bool,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Column> {
        let ws = scope.workspace("column values");
        match self {
            Self::Bool(l, r) => {
                let needs_val = l.valid.has_nulls() || r.as_ref().is_none_or(|right| right.valid.has_nulls());
                let peak = crate::materialization::buffer_bytes::<bool>(rows)
                    .saturating_add(if needs_val { crate::materialization::validity_bytes(rows) } else { 0 });
                let mut batch = ws.admit_batch(rows, peak)?;
                let cell = |i: usize| {
                    let j = if scalar { 0 } else { i };
                    kleene(l.cell(i), r.as_ref().and_then(|right| right.cell(j)), op)
                };
                let values = stats::collect_rows_in_batch((0..rows).map(|i| cell(i).unwrap_or(false)), &mut batch)?;
                let valid = if !needs_val {
                    Validity::dense()
                } else {
                    Validity::from_packed_flags_in_batch((0..rows).map(|i| cell(i).is_some()), &mut batch)?
                };
                Ok(Column { data: ColumnValues::Bool(batch.take_buffer(values)?), validity: valid })
            }
            Self::I32(l, r) => int_bitwise_column(
                rows,
                l.valid,
                r.as_ref().map(|x| x.valid),
                scalar,
                bitwise_cells(l, r, rows, scalar, move |a, b| integer_bitwise(op, a, b)),
                |buf, validity| Column { data: ColumnValues::I32(buf), validity },
                scope,
            ),
            Self::I64(l, r) => int_bitwise_column(
                rows,
                l.valid,
                r.as_ref().map(|x| x.valid),
                scalar,
                bitwise_cells(l, r, rows, scalar, move |a, b| integer_bitwise(op, a, b)),
                |buf, validity| Column { data: ColumnValues::I64(buf), validity },
                scope,
            ),
            Self::I32I64(l, r) => int_bitwise_column(
                rows,
                l.valid,
                Some(r.valid),
                scalar,
                bitwise_cells(l, Some(r), rows, scalar, move |a, b| integer_bitwise(op, a.map(i64::from), b)),
                |buf, validity| Column { data: ColumnValues::I64(buf), validity },
                scope,
            ),
            Self::I64I32(l, r) => int_bitwise_column(
                rows,
                l.valid,
                Some(r.valid),
                scalar,
                bitwise_cells(l, Some(r), rows, scalar, move |a, b| integer_bitwise(op, a, b.map(i64::from))),
                |buf, validity| Column { data: ColumnValues::I64(buf), validity },
                scope,
            ),
        }
    }
}

fn int_bitwise_column<T: Default + crate::Element>(
    rows: usize,
    left_valid: &Validity,
    right_valid: Option<&Validity>,
    scalar: bool,
    cells: impl ExactSizeIterator<Item = Option<T>>,
    build: fn(Buffer<T>, Validity) -> Column,
    scope: &mut BudgetScope<'_>,
) -> Result<Column> {
    let needs_val = matches!(right_valid, Some(rv) if !scalar && left_valid.has_nulls() && rv.has_nulls());
    let peak = crate::materialization::buffer_bytes::<T>(rows)
        .saturating_add(if needs_val { crate::materialization::validity_bytes(rows) } else { 0 });
    let mut batch = scope.workspace("column values").admit_batch(rows, peak)?;
    let values = stats::collect_rows_in_batch(cells.map(Option::unwrap_or_default), &mut batch)?;
    let valid = match right_valid {
        None => Validity::missing_prefix(rows, rows),
        Some(rv) if !left_valid.has_nulls() && !rv.has_nulls() => Validity::dense(),
        Some(rv) if scalar => {
            if rv.is_valid(0) {
                left_valid.clone()
            } else {
                Validity::missing_prefix(rows, rows)
            }
        }
        Some(rv) if !rv.has_nulls() => left_valid.clone(),
        Some(rv) if !left_valid.has_nulls() => rv.clone(),
        Some(rv) => Validity::from_packed_flags_in_batch(
            (0..rows).map(|i| left_valid.is_valid_in_bounds(i) && rv.is_valid_in_bounds(i)),
            &mut batch,
        )?,
    };
    Ok(build(batch.take_buffer(values)?, valid))
}

fn bitwise_cells<'a, L: Copy + 'a, R: Copy + 'a, T: 'a>(
    left: BitwiseSlice<'a, L>, right: Option<BitwiseSlice<'a, R>>, rows: usize, scalar: bool,
    apply: impl Fn(Option<L>, Option<R>) -> Option<T> + 'a,
) -> impl ExactSizeIterator<Item = Option<T>> + 'a {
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

    /// The arithmetic behind [`Column::binary`] / [`Column::div`] /
    /// [`Column::floordiv`], run inside its admitted plan. A cell operand is read
    /// once per row in place; it is never repeated into a row-sized column.
    pub(super) fn arith_kernel(
        &self,
        rhs: Operand<'_>,
        op: ArithOp,
        zero_divisor: bool,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Column> {
        let pair = Pair::of(self, rhs);
        let (left, right) = (pair.left, pair.right);
        left.require_numeric()?;
        right.require_numeric()?;
        let mode = ArithmeticMode::Column { zero_divisor };
        let dtype = arithmetic_dtype(left.dtype(), right.dtype(), op, mode)
            .ok_or_else(|| VolasError::DType("arithmetic operator is unsupported for two Boolean operands".into()))?;
        if matches!(rhs, Operand::Cell { cell, .. } if !cell.is_valid_in_bounds(0)) {
            return Column::na_of_funded(dtype, self.len(), scope);
        }
        pair.arithmetic(op, dtype, scope)
    }

    /// Column-to-column arithmetic carved from a caller-funded `batch`.
    pub(super) fn arith_kernel_in_batch(
        &self,
        rhs: Operand<'_>,
        op: ArithOp,
        zero_divisor: bool,
        batch: &mut AdmittedBatch,
    ) -> Result<Column> {
        let pair = Pair::of(self, rhs);
        let (left, right) = (pair.left, pair.right);
        left.require_numeric()?;
        right.require_numeric()?;
        let mode = ArithmeticMode::Column { zero_divisor };
        let dtype = arithmetic_dtype(left.dtype(), right.dtype(), op, mode)
            .ok_or_else(|| VolasError::DType("arithmetic operator is unsupported for two Boolean operands".into()))?;
        debug_assert!(!matches!(rhs, Operand::Cell { cell, .. } if !cell.is_valid_in_bounds(0)));
        pair.arithmetic_in_batch(op, dtype, batch)
    }

    /// The comparison behind [`Column::compare`], run inside its admitted plan.
    pub(super) fn compare_kernel(
        &self,
        rhs: Operand<'_>,
        op: CmpOp,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Column> {
        let pair = Pair::of(self, rhs);
        let needs_val = pair.cell.is_none() && pair.left.has_missing() && pair.right.has_missing();
        let peak = crate::materialization::buffer_bytes::<bool>(pair.rows)
            .saturating_add(if needs_val { crate::materialization::validity_bytes(pair.rows) } else { 0 });
        let mut batch = scope.workspace("column values").admit_batch(pair.rows, peak)?;
        if pair.left.has_missing() || pair.right.has_missing() {
            let validity = pair.nulls_in_batch(&mut batch)?;
            let values = pair.map_order_rows_in_batch(|order| op.matches_optional(order), &mut batch)?;
            return Ok(Column { data: ColumnValues::Bool(batch.take_buffer(values)?), validity });
        }
        let values = match (&pair.left.data, &pair.right.data, pair.cell) {
            (ColumnValues::F64(a), ColumnValues::F64(b), None) => compare_floats_in_batch(a, b, op, &mut batch)?,
            (ColumnValues::F32(a), ColumnValues::F32(b), None) => compare_floats_in_batch(a, b, op, &mut batch)?,
            (ColumnValues::F64(a), ColumnValues::F64(b), Some(CellSide::Right)) => compare_float_cell_in_batch(a, b[0], op, &mut batch)?,
            (ColumnValues::F32(a), ColumnValues::F32(b), Some(CellSide::Right)) => compare_float_cell_in_batch(a, b[0], op, &mut batch)?,
            _ => pair.map_order_rows_in_batch(|o| op.matches_optional(o), &mut batch)?,
        };
        Ok(Column { data: ColumnValues::Bool(batch.take_buffer(values)?), validity: Validity::dense() })
    }

    /// Element-wise comparison of a `Str` column against one scalar `&str`,
    /// without broadcasting the scalar across rows; the mask is admitted first.
    #[doc(hidden)]
    pub fn compare_str_scalar(&self, target: &str, op: CmpOp) -> Result<Column> {
        let ColumnValues::Str(a) = &self.data else {
            return Err(VolasError::DType(format!(
                "cannot compare a {} column with a str scalar",
                self.dtype()
            )));
        };
        let av = &self.validity;
        let n = a.len();
        let mut budget = MemoryBudget::ephemeral_host();
        let mut scope = budget.scope();
        let ws = scope.workspace("column values");
        let values = stats::collect_rows(
            (0..n).map(|i| av.is_valid_in_bounds(i) && op.matches(a.get(i).cmp(target))),
            &mut scope,
        )?;
        let out = Column {
            data: ColumnValues::Bool(Buffer::from_admitted(values, &ws)?),
            validity: av.clone(),
        };
        scope.commit();
        Ok(out)
    }

    /// The exact order of `self[i]` against `other[i]` for every row. `None` covers
    /// both missing pairs and unordered pairs containing a valid NaN. Use
    /// [`compare`](Self::compare) for truth values with validity. Orders are `str` lexically,
    /// `datetime` by instant, `bool` with `false < true`, and numeric (or bool vs
    /// numeric) pairs EXACTLY: two integer-like sides as `i64`, an
    /// integer against a float by exact order (no float64 round trip, so
    /// `2^53 + 1 > 2^53`), float against float by value. [`compare`](Self::compare)
    /// maps unordered valid floats to IEEE booleans and keeps absent pairs unknown. Two incompatible kinds are a [`VolasError::DType`];
    /// unequal lengths a [`VolasError::Shape`].
    #[doc(hidden)]
    pub fn order_rows(&self, other: &Column) -> Result<Vec<Option<Ordering>>> {
        self.require_same_len(other)?;
        let mut budget = MemoryBudget::ephemeral_host();
        let scope = budget.scope();
        let mut batch = scope
            .workspace("column values")
            .admit_batch(self.len(), crate::materialization::vec_bytes::<Option<Ordering>>(self.len()))?;
        let out = Pair::of(self, Operand::Column(other)).map_order_rows_in_batch(|o| o, &mut batch)?;
        let (vec, _owner) = out.into_parts();
        scope.commit();
        Ok(vec)
    }

    /// Construct a losslessly promoted column, admitting its output and
    /// optional validity bitmap against `budget` before allocating.
    #[doc(hidden)]
    pub fn from_scalars_in_budget(
        parts: &[(DType, Scalar)],
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        if let Some((dtype, _)) = parts.iter().find(|(dtype, value)| {
            matches!(dtype, DType::Utf8 | DType::Datetime)
                || matches!(value.dtype(), DType::Utf8 | DType::Datetime)
        }) {
            return Err(VolasError::DType(format!(
                "cannot materialize {dtype} as a numeric or bool reduction result"
            )));
        }
        let target = if !parts.is_empty() && parts.iter().all(|p| p.0 == DType::Bool) {
            DType::Bool // bool min / max stay bool (pandas)
        } else {
            parts.iter().map(|p| p.0).reduce(binary_supertype).unwrap_or(DType::F64)
        };
        let n = parts.len();
        let has_na = parts.iter().any(|&(_, s)| matches!(s, Scalar::NA(_)));
        let mut scope = budget.scope();
        let workspace = scope.workspace("scalar reduction column");
        let validity = if has_na {
            Validity::from_flags_in(parts.iter().map(|&(_, s)| !matches!(s, Scalar::NA(_))), false, &mut scope)?
        } else {
            Validity::dense()
        };
        let scalar_to_exact = |s: Scalar| -> ExactValue {
            match s {
                Scalar::F64(x) => ExactValue::Float(x),
                Scalar::F32(x) => ExactValue::Float(f64::from(x)),
                Scalar::I64(x) => ExactValue::Int(i128::from(x)),
                Scalar::I32(x) => ExactValue::Int(i128::from(x)),
                Scalar::Bool(b) => ExactValue::Int(i128::from(b)),
                Scalar::NA(_) => unreachable!("NA handled before conversion"),
            }
        };
        let col = match target {
            DType::F64 => {
                let mut values = workspace.vec::<f64>(n)?;
                for &(_, s) in parts {
                    let v = match s {
                        Scalar::NA(_) => 0.0,
                        Scalar::F64(x) => x,
                        Scalar::F32(x) => f64::from(x),
                        other => exact_into(scalar_to_exact(other), ExactTarget::F64)?.as_f64(),
                    };
                    values.try_push(v, &workspace)?;
                }
                Column { data: ColumnValues::F64(Buffer::from_admitted(values, &workspace)?), validity }
            }
            DType::F32 => {
                let mut values = workspace.vec::<f32>(n)?;
                for &(_, s) in parts {
                    let v = match s {
                        Scalar::NA(_) => 0.0,
                        Scalar::F32(x) => x,
                        other => exact_into(scalar_to_exact(other), ExactTarget::F32)?.as_f32(),
                    };
                    values.try_push(v, &workspace)?;
                }
                Column { data: ColumnValues::F32(Buffer::from_admitted(values, &workspace)?), validity }
            }
            DType::I64 => {
                let mut values = workspace.vec::<i64>(n)?;
                for &(_, s) in parts {
                    let v = match s {
                        Scalar::NA(_) => 0,
                        Scalar::I64(x) => x,
                        Scalar::I32(x) => i64::from(x),
                        Scalar::Bool(b) => i64::from(b),
                        other => exact_into(scalar_to_exact(other), ExactTarget::I64)?.as_i64(),
                    };
                    values.try_push(v, &workspace)?;
                }
                Column { data: ColumnValues::I64(Buffer::from_admitted(values, &workspace)?), validity }
            }
            DType::I32 => {
                let mut values = workspace.vec::<i32>(n)?;
                for &(_, s) in parts {
                    let v = match s {
                        Scalar::NA(_) => 0,
                        Scalar::I32(x) => x,
                        Scalar::Bool(b) => i32::from(b),
                        other => exact_into(scalar_to_exact(other), ExactTarget::I32)?.as_i32(),
                    };
                    values.try_push(v, &workspace)?;
                }
                Column { data: ColumnValues::I32(Buffer::from_admitted(values, &workspace)?), validity }
            }
            DType::Bool => {
                let mut values = workspace.vec::<bool>(n)?;
                for &(_, s) in parts {
                    let v = match s {
                        Scalar::NA(_) => false,
                        Scalar::Bool(b) => b,
                        other => return Err(VolasError::DType(format!("cannot store {} values in a bool column", other.dtype()))),
                    };
                    values.try_push(v, &workspace)?;
                }
                Column { data: ColumnValues::Bool(Buffer::from_admitted(values, &workspace)?), validity }
            }
            DType::Utf8 | DType::Datetime => unreachable!("reduction result dtype checked above"),
        };
        scope.commit();
        Ok(col)
    }

    /// Whether the values are monotonically non-decreasing (`increasing`) or
    /// non-increasing (pandas `is_monotonic_*`), by each dtype's own order through
    /// [`compare`](Self::compare) — exact for int64, lexical for str, by instant for
    /// datetime. Any missing cell makes it false (pandas).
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

    /// Complement a checked boolean or integer column, carrying its validity.
    pub(super) fn not_kernel(operand: BitwiseOperand<'_>, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let ws = scope.workspace("column values");
        match operand {
            BitwiseOperand::Bool(v) => {
                let mut batch = ws.admit_batch(
                    v.values.len(),
                    crate::materialization::buffer_bytes::<bool>(v.values.len()),
                )?;
                let values = stats::collect_rows_in_batch(
                    (0..v.values.len()).map(|i| v.valid.is_valid_in_bounds(i) && !v.values[i]),
                    &mut batch,
                )?;
                Ok(Column { data: ColumnValues::Bool(batch.take_buffer(values)?), validity: v.valid.clone() })
            }
            BitwiseOperand::I32(v) => {
                let mut batch = ws.admit_batch(
                    v.values.len(),
                    crate::materialization::buffer_bytes::<i32>(v.values.len()),
                )?;
                let values = stats::collect_rows_in_batch(
                    (0..v.values.len()).map(|i| if v.valid.is_valid_in_bounds(i) { !v.values[i] } else { 0 }),
                    &mut batch,
                )?;
                Ok(Column { data: ColumnValues::I32(batch.take_buffer(values)?), validity: v.valid.clone() })
            }
            BitwiseOperand::I64(v) => {
                let mut batch = ws.admit_batch(
                    v.values.len(),
                    crate::materialization::buffer_bytes::<i64>(v.values.len()),
                )?;
                let values = stats::collect_rows_in_batch(
                    (0..v.values.len()).map(|i| if v.valid.is_valid_in_bounds(i) { !v.values[i] } else { 0 }),
                    &mut batch,
                )?;
                Ok(Column { data: ColumnValues::I64(batch.take_buffer(values)?), validity: v.valid.clone() })
            }
        }
    }

    /// The truth value of element `i`, or `None` when it is missing — the one
    /// validity-aware boolean conversion behind `bool()` of a one-element
    /// Series, masks and `any` / `all`. A bool reads its
    /// value, a number `x != 0` (IEEE `NaN != 0.0` is `true`, as Python `bool(float('nan'))`),
    /// a str `!s.is_empty()`, a datetime `ns != 0` (Python truthiness); a missing
    /// cell (`NA`) is never read as a value, whatever payload it carries.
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


/// Keep both closures statically dispatched so homogeneous comparisons can
/// vectorize, without an indirect call per cell or an intermediate order vector.
#[inline]
pub(super) fn mapped_orders_in_batch<T>(
    n: usize,
    map: &impl Fn(Option<Ordering>) -> T,
    key: impl Fn(usize) -> Option<Ordering>,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<T>> {
    stats::collect_rows_in_batch((0..n).map(key).map(map), batch)
}

/// Native IEEE predicates for homogeneous floats. Select the operator once and
/// write the bools directly, without computing a three-way order per value.
/// The caller has checked the slice lengths.
fn compare_floats_in_batch<T: PartialOrd>(
    a: &[T],
    b: &[T],
    op: CmpOp,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<bool>> {
    let pairs = || a.iter().zip(b);
    match op {
        CmpOp::Eq => stats::collect_rows_in_batch(pairs().map(|(x, y)| x == y), batch),
        CmpOp::Ne => stats::collect_rows_in_batch(pairs().map(|(x, y)| x != y), batch),
        CmpOp::Lt => stats::collect_rows_in_batch(pairs().map(|(x, y)| x < y), batch),
        CmpOp::Le => stats::collect_rows_in_batch(pairs().map(|(x, y)| x <= y), batch),
        CmpOp::Gt => stats::collect_rows_in_batch(pairs().map(|(x, y)| x > y), batch),
        CmpOp::Ge => stats::collect_rows_in_batch(pairs().map(|(x, y)| x >= y), batch),
    }
}

/// [`compare_floats_in_batch`] of every row against one cell `y`.
fn compare_float_cell_in_batch<T: PartialOrd + Copy>(
    a: &[T],
    y: T,
    op: CmpOp,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<bool>> {
    let rows = || a.iter();
    match op {
        CmpOp::Eq => stats::collect_rows_in_batch(rows().map(|&x| x == y), batch),
        CmpOp::Ne => stats::collect_rows_in_batch(rows().map(|&x| x != y), batch),
        CmpOp::Lt => stats::collect_rows_in_batch(rows().map(|&x| x < y), batch),
        CmpOp::Le => stats::collect_rows_in_batch(rows().map(|&x| x <= y), batch),
        CmpOp::Gt => stats::collect_rows_in_batch(rows().map(|&x| x > y), batch),
        CmpOp::Ge => stats::collect_rows_in_batch(rows().map(|&x| x >= y), batch),
    }
}
