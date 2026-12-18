//! Row pairing for the binary column kernels: two equal-length columns, or one
//! column with a one-row cell on either side that every row reads in place.

use super::*;
use super::ops::{float_floordiv, float_floordiv_slice_in_batch, mapped_orders_in_batch, with_float_binop};
use crate::materialization::{AdmittedBatch, AdmittedVec, BudgetScope};

enum SliceOrAdmitted<'a, T> {
    Borrowed(&'a [T]),
    Owned(AdmittedVec<T>),
}

impl<T> SliceOrAdmitted<'_, T> {
    fn reclaim(self, batch: &mut AdmittedBatch) {
        if let Self::Owned(vec) = self {
            batch.reclaim_scratch(vec);
        }
    }
}

impl<T> std::ops::Deref for SliceOrAdmitted<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

type Float64Operands<'a> = (SliceOrAdmitted<'a, f64>, SliceOrAdmitted<'a, f64>);

/// Which operand of a [`Pair`] is the one-row cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CellSide {
    Left,
    Right,
}

/// The operands of a binary kernel in evaluation order.
#[derive(Clone, Copy)]
pub(super) struct Pair<'a> {
    pub(super) left: &'a Column,
    pub(super) right: &'a Column,
    pub(super) cell: Option<CellSide>,
    pub(super) rows: usize,
}

/// Run `$body` with `$li` / `$ri` bound to the row each output row reads on the
/// left / right side, monomorphized per pairing so the column-column loops keep
/// their direct indexing.
macro_rules! with_rows {
    ($pair:expr, |$li:ident, $ri:ident| $body:expr) => {
        match $pair.cell {
            None => {
                let ($li, $ri) = (|i: usize| i, |i: usize| i);
                $body
            }
            Some(CellSide::Left) => {
                let ($li, $ri) = (|_: usize| 0, |i: usize| i);
                $body
            }
            Some(CellSide::Right) => {
                let ($li, $ri) = (|i: usize| i, |_: usize| 0);
                $body
            }
        }
    };
}

impl<'a> Pair<'a> {
    pub(super) fn of(col: &'a Column, rhs: Operand<'a>) -> Self {
        let rows = col.len();
        match rhs {
            Operand::Column(other) => Pair { left: col, right: other, cell: None, rows },
            Operand::Cell { cell, reflected: false } => Pair { left: col, right: cell, cell: Some(CellSide::Right), rows },
            Operand::Cell { cell, reflected: true } => Pair { left: cell, right: col, cell: Some(CellSide::Left), rows },
        }
    }

    /// A homogeneous float result: the row-paired slice kernel, or `f` against
    /// the cell for every row of the column.
    fn floats_in_batch<T: Copy, U: Default>(
        &self,
        a: &[T],
        b: &[T],
        valid: &Validity,
        paired: impl FnOnce(&[T], &[T], &mut AdmittedBatch) -> Result<AdmittedVec<U>>,
        f: impl Fn(T, T) -> U,
        batch: &mut AdmittedBatch,
    ) -> Result<AdmittedVec<U>> {
        if valid.has_nulls() {
            return with_rows!(self, |li, ri| {
                stats::collect_rows_in_batch(
                    (0..self.rows).map(|i| {
                        if valid.is_valid_in_bounds(i) { f(a[li(i)], b[ri(i)]) } else { U::default() }
                    }),
                    batch,
                )
            });
        }
        match self.cell {
            None => paired(a, b, batch),
            Some(CellSide::Right) => map_rows_in_batch(a, |x| f(x, b[0]), batch),
            Some(CellSide::Left) => map_rows_in_batch(b, |y| f(a[0], y), batch),
        }
    }

    /// IEEE `+ - *`, with the operator chosen once outside the row loop.
    fn float_binary_in_batch<T>(
        &self,
        a: &[T],
        b: &[T],
        op: BinOp,
        valid: &Validity,
        batch: &mut AdmittedBatch,
    ) -> Result<AdmittedVec<T>>
    where
        T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
    {
        with_float_binop!(op, apply => self.paired_values_in_batch(a, b, valid, apply, batch))
    }

    fn paired_values_in_batch<T: Copy, U: Default>(
        &self,
        a: &[T],
        b: &[T],
        valid: &Validity,
        f: impl Fn(T, T) -> U,
        batch: &mut AdmittedBatch,
    ) -> Result<AdmittedVec<U>> {
        self.floats_in_batch(a, b, valid, |a, b, batch| float_output_in_batch(a, b, &f, batch), &f, batch)
    }

    pub(super) fn nulls_in_batch(&self, batch: &mut AdmittedBatch) -> Result<Validity> {
        let (column, cell) = match self.cell {
            None => {
                let a = self.left.validity();
                let b = self.right.validity();
                if !a.has_nulls() {
                    return Ok(b.clone());
                }
                if !b.has_nulls() {
                    return Ok(a.clone());
                }
                return Validity::from_packed_flags_in_batch(
                    (0..self.rows).map(|i| a.is_valid_in_bounds(i) && b.is_valid_in_bounds(i)),
                    batch,
                );
            }
            Some(CellSide::Left) => (self.right, self.left),
            Some(CellSide::Right) => (self.left, self.right),
        };
        if cell.is_valid(0) {
            Ok(column.validity().clone())
        } else {
            Ok(Validity::missing_prefix(self.rows, self.rows))
        }
    }

    /// Checked integer arithmetic over the present row pairs.
    fn checked_in_batch<T: Numeric>(
        &self,
        a: &[T],
        b: &[T],
        op: BinOp,
        valid: &Validity,
        batch: &mut AdmittedBatch,
    ) -> Result<AdmittedVec<T>> {
        with_rows!(self, |li, ri| {
            binary_kernel_in_batch(self.rows, |i| (a[li(i)], b[ri(i)]), op, valid, batch)
        })
    }

    pub(super) fn arithmetic(&self, op: ArithOp, dtype: DType, scope: &mut BudgetScope<'_>) -> Result<Column> {
        use crate::materialization::{buffer_bytes, validity_bytes, vec_bytes};
        let (l, r) = (self.left, self.right);
        let val_bytes = if self.cell.is_none() && l.has_missing() && r.has_missing() {
            validity_bytes(self.rows)
        } else {
            0
        };
        let (out_buf, out_vec) = match dtype {
            DType::Bool => (buffer_bytes::<bool>(self.rows), vec_bytes::<bool>(self.rows)),
            DType::I32 => (buffer_bytes::<i32>(self.rows), vec_bytes::<i32>(self.rows)),
            DType::I64 => (buffer_bytes::<i64>(self.rows), vec_bytes::<i64>(self.rows)),
            DType::F32 => (buffer_bytes::<f32>(self.rows), vec_bytes::<f32>(self.rows)),
            _ => (buffer_bytes::<f64>(self.rows), vec_bytes::<f64>(self.rows)),
        };
        let conv_bytes = match (op, dtype, &l.data, &r.data) {
            (ArithOp::Bin(_), DType::I64, _, _) | (ArithOp::FloorDiv, DType::I64 | DType::I32, _, _) => {
                let lc = if l.as_i64().is_some() { 0 } else { vec_bytes::<i64>(l.len()) };
                let rc = if r.as_i64().is_some() { 0 } else { vec_bytes::<i64>(r.len()) };
                lc.saturating_add(rc)
            }
            (ArithOp::Bin(_), DType::I32, _, _) => {
                let lc = if matches!(l.data, ColumnValues::I32(_)) { 0 } else { vec_bytes::<i32>(l.len()) };
                let rc = if matches!(r.data, ColumnValues::I32(_)) { 0 } else { vec_bytes::<i32>(r.len()) };
                lc.saturating_add(rc)
            }
            (ArithOp::Div, DType::F64, ColumnValues::F32(_), ColumnValues::F32(_)) => 0,
            (_, DType::F64, _, _) => {
                let lc = if l.as_f64().is_some() { 0 } else { vec_bytes::<f64>(l.len()) };
                let rc = if r.as_f64().is_some() { 0 } else { vec_bytes::<f64>(r.len()) };
                lc.saturating_add(rc)
            }
            _ => 0,
        };
        let peak = val_bytes.saturating_add(conv_bytes.saturating_add(out_vec).max(out_buf));
        let mut batch = scope.workspace("column values").admit_batch(self.rows, peak)?;
        self.arithmetic_in_batch(op, dtype, &mut batch)
    }

    pub(super) fn arithmetic_in_batch(
        &self,
        op: ArithOp,
        dtype: DType,
        batch: &mut AdmittedBatch,
    ) -> Result<Column> {
        let (l, r) = (self.left, self.right);
        let valid = self.nulls_in_batch(batch)?;
        match (op, dtype, &l.data, &r.data) {
            (ArithOp::Bin(op), DType::Bool, ColumnValues::Bool(a), ColumnValues::Bool(b)) => {
                let values = match op {
                    BinOp::Add => self.paired_values_in_batch(a, b, &valid, |x, y| x || y, batch)?,
                    BinOp::Mul => self.paired_values_in_batch(a, b, &valid, |x, y| x && y, batch)?,
                    BinOp::Sub => unreachable!("Boolean subtraction is rejected before arithmetic"),
                };
                Ok(Column { data: ColumnValues::Bool(batch.take_buffer(values)?), validity: valid })
            }
            (ArithOp::Bin(op), DType::I64, _, _) => {
                let left = l.i64_values_in_batch(batch)?;
                let right = r.i64_values_in_batch(batch)?;
                let out = self.checked_in_batch(&left, &right, op, &valid, batch)?;
                left.reclaim(batch);
                right.reclaim(batch);
                Ok(Column { data: ColumnValues::I64(batch.take_buffer(out)?), validity: valid })
            }
            (ArithOp::Bin(op), DType::I32, _, _) => {
                let left = l.i32_values_in_batch(batch)?;
                let right = r.i32_values_in_batch(batch)?;
                let out = self.checked_in_batch(&left, &right, op, &valid, batch)?;
                left.reclaim(batch);
                right.reclaim(batch);
                Ok(Column { data: ColumnValues::I32(batch.take_buffer(out)?), validity: valid })
            }
            (ArithOp::FloorDiv, DType::I64 | DType::I32, _, _) => self.integer_floordiv_in_batch(dtype, valid, batch),
            (ArithOp::Bin(op), DType::F32, ColumnValues::F32(a), ColumnValues::F32(b)) => {
                let values = self.float_binary_in_batch(a, b, op, &valid, batch)?;
                Column::from_f32_buffer(batch.take_buffer(values)?, valid)
            }
            (ArithOp::Div, DType::F64, ColumnValues::F32(a), ColumnValues::F32(b)) => {
                let values = self.paired_values_in_batch(a, b, &valid, |x, y| f64::from(x) / f64::from(y), batch)?;
                Column::from_f64_buffer(batch.take_buffer(values)?, valid)
            }
            (_, DType::F64, _, _) => {
                let (left, right) = self.float64_operands_in_batch(op, &valid, batch)?;
                let values = match op {
                    ArithOp::Bin(op) => self.float_binary_in_batch(&left, &right, op, &valid, batch)?,
                    ArithOp::Div => self.paired_values_in_batch(&left, &right, &valid, std::ops::Div::div, batch)?,
                    ArithOp::FloorDiv => self.floats_in_batch(&left, &right, &valid, float_floordiv_slice_in_batch, float_floordiv, batch)?,
                };
                left.reclaim(batch);
                right.reclaim(batch);
                Column::from_f64_buffer(batch.take_buffer(values)?, valid)
            }
            _ => unreachable!("arithmetic output dtype was validated"),
        }
    }

    fn float64_operands_in_batch(
        &self,
        op: ArithOp,
        valid: &Validity,
        batch: &mut AdmittedBatch,
    ) -> Result<Float64Operands<'a>> {
        let name = op.float_domain_name();
        let mut values = |column: &'a Column, side| -> Result<SliceOrAdmitted<'a, f64>> {
            if let Some(values) = column.as_f64() {
                return Ok(SliceOrAdmitted::Borrowed(values));
            }
            let is_cell = self.cell == Some(side);
            let dense_all = !valid.has_nulls() && self.rows > 0;
            let present = |i| {
                if dense_all {
                    true
                } else if is_cell {
                    valid.null_count() < self.rows
                } else {
                    valid.is_valid_in_bounds(i)
                }
            };
            let rows = column.len();
            if let Some(integers) = column.as_i64() {
                if let Some(value) = (0..rows)
                    .filter(|&i| present(i))
                    .map(|i| integers[i])
                    .find(|&value| !in_f64_domain(value))
                {
                    return Err(outside_f64_domain(value, name));
                }
            }
            Ok(SliceOrAdmitted::Owned(stats::collect_rows_in_batch(
                (0..rows).map(|i| if present(i) { column.get_f64(i) } else { 0.0 }),
                batch,
            )?))
        };
        Ok((values(self.left, CellSide::Left)?, values(self.right, CellSide::Right)?))
    }

    /// Whether integer floor division of this pair meets a present zero divisor
    /// of a present dividend, which promotes the whole result to float64. Only an
    /// integer supertype of two numeric (or bool) operands can.
    pub(super) fn zero_divisor(&self) -> bool {
        let (l, r) = (self.left, self.right);
        let numeric = |c: &Column| c.dtype().is_numeric() || c.dtype() == DType::Bool;
        if !(numeric(l) && numeric(r) && matches!(binary_supertype(l.dtype(), r.dtype()), DType::I64 | DType::I32)) {
            return false;
        }
        let n = self.rows;
        let zero = |c: &Column, i: usize| c.is_valid_in_bounds(i) && c.get_i64(i) == 0;
        match self.cell {
            // A divisor cell is read once; a dividend cell once per divisor row.
            Some(CellSide::Right) => zero(r, 0) && (0..n).any(|i| l.is_valid_in_bounds(i)),
            Some(CellSide::Left) => l.is_valid_in_bounds(0) && (0..n).any(|i| zero(r, i)),
            None => (0..n).any(|i| l.is_valid_in_bounds(i) && zero(r, i)),
        }
    }

    fn integer_floordiv_in_batch(
        &self,
        dtype: DType,
        valid: Validity,
        batch: &mut AdmittedBatch,
    ) -> Result<Column> {
        let n = self.rows;
        let (a, b) = (self.left.i64_values_in_batch(batch)?, self.right.i64_values_in_batch(batch)?);
        let fail = || overflow(dtype, "`//`");
        let masked = valid.has_nulls();
        with_rows!(self, |li, ri| {
            let quotient = |i| {
                if masked && !valid.is_valid_in_bounds(i) {
                    Ok(0)
                } else {
                    ifloordiv(a[li(i)], b[ri(i)]).ok_or_else(fail)
                }
            };
            if dtype == DType::I32 {
                let values = stats::try_collect_in_batch(
                    n,
                    (0..n).map(|i| i32::try_from(quotient(i)?).map_err(|_| fail())),
                    batch,
                )?;
                a.reclaim(batch);
                b.reclaim(batch);
                Ok(Column { data: ColumnValues::I32(batch.take_buffer(values)?), validity: valid })
            } else {
                let values = stats::try_collect_in_batch(n, (0..n).map(quotient), batch)?;
                a.reclaim(batch);
                b.reclaim(batch);
                Ok(Column { data: ColumnValues::I64(batch.take_buffer(values)?), validity: valid })
            }
        })
    }

    pub(super) fn check_comparable(&self) -> Result<()> {
        check_comparable_dtypes(self.left.dtype(), self.right.dtype())
    }

    /// The exact order of every row pair, mapped to its final representation
    /// (see [`Column::order_rows`]).
    pub(super) fn map_order_rows_in_batch<T>(
        &self,
        map: impl Fn(Option<Ordering>) -> T,
        batch: &mut AdmittedBatch,
    ) -> Result<AdmittedVec<T>> {
        if self.cell.is_none() {
            self.left.require_same_len(self.right)?;
        }
        let (a, b, n) = (self.left, self.right, self.rows);
        let (xv, yv) = (&a.validity, &b.validity);
        let numeric_like = |c: &Column| c.dtype().is_numeric() || matches!(c.data, ColumnValues::Bool(_));
        with_rows!(self, |li, ri| match (&a.data, &b.data) {
            (ColumnValues::F64(x), ColumnValues::F64(y)) => mapped_orders_in_batch(n, &map, |i| {
                (xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten()
            }, batch),
            (ColumnValues::F32(x), ColumnValues::F32(y)) => mapped_orders_in_batch(n, &map, |i| {
                (xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten()
            }, batch),
            (ColumnValues::Str(x), ColumnValues::Str(y)) => mapped_orders_in_batch(n, &map, |i| {
                let (p, q) = (li(i), ri(i));
                // SAFETY: `p` / `q` are rows of their columns: `i < n` and the
                // operands were checked to pair `n` rows (or to be one cell).
                (xv.is_valid(p) && yv.is_valid(q)).then(|| unsafe { x.get_unchecked(p).cmp(y.get_unchecked(q)) })
            }, batch),
            (ColumnValues::Datetime(x), ColumnValues::Datetime(y)) => mapped_orders_in_batch(n, &map, |i| {
                let (p, q) = (li(i), ri(i));
                (xv.is_valid_in_bounds(p) && yv.is_valid_in_bounds(q)).then(|| x[p].cmp(&y[q]))
            }, batch),
            (ColumnValues::Bool(x), ColumnValues::Bool(y)) => mapped_orders_in_batch(n, &map, |i| {
                (xv.is_valid(li(i)) && yv.is_valid(ri(i))).then(|| x[li(i)].cmp(&y[ri(i)]))
            }, batch),
            _ if numeric_like(a) && numeric_like(b) => match (a.dtype().is_float(), b.dtype().is_float()) {
                (true, true) => mapped_orders_in_batch(n, &map, |i| a.valid_float_at(li(i)).zip(b.valid_float_at(ri(i))).and_then(|(x, y)| x.partial_cmp(&y)), batch),
                (false, false) => mapped_orders_in_batch(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| a.get_i64(li(i)).cmp(&b.get_i64(ri(i))))
                }, batch),
                (false, true) => mapped_orders_in_batch(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| cmp_i64_f64(a.get_i64(li(i)), b.get_f64(ri(i)))).flatten()
                }, batch),
                (true, false) => mapped_orders_in_batch(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i)))
                        .then(|| cmp_i64_f64(b.get_i64(ri(i)), a.get_f64(li(i))).map(Ordering::reverse))
                        .flatten()
                }, batch),
            },
            _ => {
                check_comparable_dtypes(a.dtype(), b.dtype())?;
                unreachable!("covered comparable dtype pair ({}, {})", a.dtype(), b.dtype())
            }
        })
    }
}

/// Single comparison-compatibility owner: two columns (or a column and a typed
/// scalar/probe) are comparable iff they have the same [`DType`] or both are
/// numeric / `Bool`.
#[doc(hidden)]
pub fn check_comparable_dtypes(left: DType, right: DType) -> Result<()> {
    if left == right
        || (left.is_numeric() || left == DType::Bool)
            && (right.is_numeric() || right == DType::Bool)
    {
        Ok(())
    } else {
        Err(VolasError::DType(format!(
            "cannot compare a {left} column with a {right} column"
        )))
    }
}

impl Column {
    /// The values as `i64` for an integer operation: an `I64` column is read in
    /// place; a narrower integer or bool column is widened into one admitted buffer.
    fn i64_values_in_batch(&self, batch: &mut AdmittedBatch) -> Result<SliceOrAdmitted<'_, i64>> {
        Ok(match &self.data {
            ColumnValues::I64(v) => SliceOrAdmitted::Borrowed(v.as_slice()),
            ColumnValues::I32(v) => SliceOrAdmitted::Owned(map_rows_in_batch(v, i64::from, batch)?),
            ColumnValues::Bool(v) => SliceOrAdmitted::Owned(map_rows_in_batch(v, i64::from, batch)?),
            _ => unreachable!("integer arithmetic operands are I64, I32, or Bool"),
        })
    }

    /// The values as `i32` (an `I32` column in place, a bool column as 0 / 1).
    fn i32_values_in_batch(&self, batch: &mut AdmittedBatch) -> Result<SliceOrAdmitted<'_, i32>> {
        Ok(match &self.data {
            ColumnValues::I32(v) => SliceOrAdmitted::Borrowed(v.as_slice()),
            ColumnValues::Bool(v) => SliceOrAdmitted::Owned(map_rows_in_batch(v, i32::from, batch)?),
            _ => unreachable!("i32 arithmetic operands are I32 or Bool"),
        })
    }
}

/// `f` of every row into an exactly sized buffer carved from `batch`.
fn map_rows_in_batch<T: Copy, U>(
    values: &[T],
    f: impl Fn(T) -> U,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<U>> {
    let mut out = batch.take_vec::<U>(values.len(), "column values")?;
    for &x in values {
        out.push_reserved(f(x));
    }
    Ok(out)
}

/// Apply a typed operation to paired dense values carved from `batch`.
pub(super) fn float_output_in_batch<T: Copy, U>(
    a: &[T],
    b: &[T],
    f: impl Fn(T, T) -> U,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<U>> {
    let mut out = batch.take_vec::<U>(a.len(), "column values")?;
    for (&x, &y) in a.iter().zip(b) {
        out.push_reserved(f(x, y));
    }
    Ok(out)
}

/// Checked element-wise `Add` / `Sub` / `Mul` carved from `batch`.
fn binary_kernel_in_batch<T: Numeric>(
    n: usize,
    pair_at: impl Fn(usize) -> (T, T),
    op: BinOp,
    valid: &Validity,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<T>> {
    type Op<T> = fn(T, T) -> Option<T>;
    let (f, name): (Op<T>, &str) = match op {
        BinOp::Add => (T::checked_add, "`+`"),
        BinOp::Sub => (T::checked_sub, "`-`"),
        BinOp::Mul => (T::checked_mul, "`*`"),
    };
    let dense = !valid.has_nulls();
    stats::try_collect_in_batch(
        n,
        (0..n).map(|i| {
            if dense || valid.is_valid_in_bounds(i) {
                let (x, y) = pair_at(i);
                f(x, y).ok_or_else(|| overflow(T::DTYPE, name))
            } else {
                Ok(T::ZERO)
            }
        }),
        batch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_column(dtype: DType) -> Column {
        match dtype {
            DType::F64 => Column::f64(vec![1.0]),
            DType::F32 => Column::f32(vec![1.0]),
            DType::I64 => Column::i64(vec![1]),
            DType::I32 => Column::i32(vec![1]),
            DType::Bool => Column::bool(vec![true]),
            DType::Utf8 => Column::str(vec!["a".into()]),
            DType::Datetime => Column::datetime(vec![0]).unwrap(),
        }
    }

    #[test]
    fn check_comparable_dtypes_full_matrix_matches_pair_and_oracle() {
        let is_numeric_or_bool = |dt: DType| {
            matches!(dt, DType::F64 | DType::F32 | DType::I64 | DType::I32 | DType::Bool)
        };
        for left in DType::ALL {
            let lcol = sample_column(left);
            for right in DType::ALL {
                let rcol = sample_column(right);
                let expected_ok =
                    left == right || (is_numeric_or_bool(left) && is_numeric_or_bool(right));
                let direct = check_comparable_dtypes(left, right);
                let via_pair = Pair::of(&lcol, Operand::Column(&rcol)).check_comparable();
                assert_eq!(direct.is_ok(), expected_ok, "({left}, {right})");
                assert_eq!(direct, via_pair, "({left}, {right})");
                if !expected_ok {
                    assert_eq!(
                        direct.unwrap_err(),
                        VolasError::DType(format!(
                            "cannot compare a {left} column with a {right} column"
                        ))
                    );
                }
            }
        }
    }
}
