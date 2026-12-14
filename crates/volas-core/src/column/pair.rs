//! Row pairing for the binary column kernels: two equal-length columns, or one
//! column with a one-row cell on either side that every row reads in place.

use std::borrow::Cow;

type Float64Operands<'a> = (Cow<'a, [f64]>, Cow<'a, [f64]>);

use super::*;
use super::ops::{float_floordiv, float_floordiv_slice, mapped_orders, with_float_binop};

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
    fn floats<T: Copy, U: Default>(
        &self,
        a: &[T],
        b: &[T],
        valid: &Validity,
        paired: impl FnOnce(&[T], &[T]) -> Result<Vec<U>>,
        f: impl Fn(T, T) -> U,
    ) -> Result<Vec<U>> {
        if valid.has_nulls() {
            return with_rows!(self, |li, ri| {
                stats::collect_rows((0..self.rows).map(|i| {
                    if valid.is_valid_in_bounds(i) { f(a[li(i)], b[ri(i)]) } else { U::default() }
                }))
            });
        }
        match self.cell {
            None => paired(a, b),
            Some(CellSide::Right) => map_rows(a, |x| f(x, b[0])),
            Some(CellSide::Left) => map_rows(b, |y| f(a[0], y)),
        }
    }

    /// IEEE `+ - *`, with the operator chosen once outside the row loop.
    fn float_binary<T>(&self, a: &[T], b: &[T], op: BinOp, valid: &Validity) -> Result<Vec<T>>
    where
        T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
    {
        with_float_binop!(op, apply => self.paired_values(a, b, valid, apply))
    }

    fn paired_values<T: Copy, U: Default>(
        &self, a: &[T], b: &[T], valid: &Validity, f: impl Fn(T, T) -> U,
    ) -> Result<Vec<U>> {
        self.floats(a, b, valid, |a, b| float_output(a, b, &f), &f)
    }

    /// Present only where both operands are: the missing-value rule for a
    /// dtype-preserving binary op. A present cell keeps the column's validity; a
    /// missing cell makes every row missing.
    pub(super) fn allocates_validity(&self) -> bool {
        match self.cell {
            None => self.left.has_missing() && self.right.has_missing(),
            Some(CellSide::Left) => !self.left.is_valid(0),
            Some(CellSide::Right) => !self.right.is_valid(0),
        }
    }

    pub(super) fn nulls(&self) -> Result<Validity> {
        let (column, cell) = match self.cell {
            None => {
                let a = self.left.validity();
                let b = self.right.validity();
                return a.and(b);
            }
            Some(CellSide::Left) => (self.right, self.left),
            Some(CellSide::Right) => (self.left, self.right),
        };
        if cell.is_valid(0) {
            Ok(column.validity().clone())
        } else {
            Validity::from_valid_iter(self.rows, std::iter::repeat_n(false, self.rows))
        }
    }

    /// Checked integer arithmetic over the present row pairs.
    fn checked<T: Numeric>(&self, a: &[T], b: &[T], op: BinOp, valid: &Validity) -> Result<Vec<T>> {
        with_rows!(self, |li, ri| {
            binary_kernel(self.rows, |i| (a[li(i)], b[ri(i)]), op, valid)
        })
    }

    pub(super) fn arithmetic(&self, op: ArithOp, dtype: DType) -> Result<Column> {
        let valid = self.nulls()?;
        let (l, r) = (self.left, self.right);
        match (op, dtype, &l.data, &r.data) {
            (ArithOp::Bin(op), DType::Bool, ColumnValues::Bool(a), ColumnValues::Bool(b)) => {
                let values = match op {
                    BinOp::Add => self.paired_values(a, b, &valid, |x, y| x || y)?,
                    BinOp::Mul => self.paired_values(a, b, &valid, |x, y| x && y)?,
                    BinOp::Sub => unreachable!("Boolean subtraction is rejected before arithmetic"),
                };
                Ok(Column::bool_masked(values, valid))
            }
            (ArithOp::Bin(op), DType::I64, _, _) => {
                let out = self.checked(&l.i64_values()?, &r.i64_values()?, op, &valid)?;
                Ok(Column::i64_masked(out, valid))
            }
            (ArithOp::Bin(op), DType::I32, _, _) => {
                let out = self.checked(&l.i32_values()?, &r.i32_values()?, op, &valid)?;
                Ok(Column::i32_masked(out, valid))
            }
            (ArithOp::FloorDiv, DType::I64 | DType::I32, _, _) => self.integer_floordiv(dtype, valid),
            (ArithOp::Bin(op), DType::F32, ColumnValues::F32(a), ColumnValues::F32(b)) =>
                Column::f32_with(self.float_binary(a, b, op, &valid)?, valid),
            (ArithOp::Div, DType::F64, ColumnValues::F32(a), ColumnValues::F32(b)) =>
                Column::f64_with(self.paired_values(a, b, &valid, |x, y| f64::from(x) / f64::from(y))?, valid),
            (_, DType::F64, _, _) => {
                let (left, right) = self.float64_operands(op, &valid)?;
                let values = match op {
                    ArithOp::Bin(op) => self.float_binary(&left, &right, op, &valid)?,
                    ArithOp::Div => self.paired_values(&left, &right, &valid, std::ops::Div::div)?,
                    ArithOp::FloorDiv => self.floats(&left, &right, &valid, float_floordiv_slice, float_floordiv)?,
                };
                Column::f64_with(values, valid)
            }
            _ => unreachable!("arithmetic output dtype was validated"),
        }
    }

    fn float64_operands(&self, op: ArithOp, valid: &Validity) -> Result<Float64Operands<'a>> {
        let name = op.float_domain_name();
        let values = |column: &'a Column, side| -> Result<Cow<'a, [f64]>> {
            if let Some(values) = column.as_f64() {
                return Ok(Cow::Borrowed(values));
            }
            if !valid.has_nulls() && self.rows > 0 {
                return column.f64_domain(name);
            }
            let is_cell = self.cell == Some(side);
            let present = |i| {
                if is_cell { valid.null_count() < self.rows } else { valid.is_valid_in_bounds(i) }
            };
            let rows = column.len();
            if let Some(integers) = column.as_i64() {
                if let Some(value) = (0..rows).filter(|&i| present(i))
                    .map(|i| integers[i]).find(|&value| !in_f64_domain(value))
                {
                    return Err(outside_f64_domain(value, name));
                }
            }
            Ok(Cow::Owned(stats::collect_rows((0..rows).map(|i| if present(i) { column.get_f64(i) } else { 0.0 }))?))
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

    fn integer_floordiv(&self, dtype: DType, valid: Validity) -> Result<Column> {
        let n = self.rows;
        let (a, b) = (self.left.i64_values()?, self.right.i64_values()?);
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
                let values = stats::try_collect(n, (0..n).map(|i| {
                    i32::try_from(quotient(i)?).map_err(|_| fail())
                }))?;
                Ok(Column::i32_masked(values, valid))
            } else {
                let values = stats::try_collect(n, (0..n).map(quotient))?;
                Ok(Column::i64_masked(values, valid))
            }
        })
    }

    pub(super) fn check_comparable(&self) -> Result<()> {
        check_comparable_dtypes(self.left.dtype(), self.right.dtype())
    }

    /// The exact order of every row pair, mapped to its final representation
    /// (see [`Column::order_rows`]).
    pub(super) fn map_order_rows<T>(&self, map: impl Fn(Option<Ordering>) -> T) -> Result<Vec<T>> {
        if self.cell.is_none() {
            self.left.require_same_len(self.right)?;
        }
        let (a, b, n) = (self.left, self.right, self.rows);
        let (xv, yv) = (&a.validity, &b.validity);
        let numeric_like = |c: &Column| c.dtype().is_numeric() || matches!(c.data, ColumnValues::Bool(_));
        with_rows!(self, |li, ri| match (&a.data, &b.data) {
            (ColumnValues::F64(x), ColumnValues::F64(y)) => mapped_orders(n, &map, |i| {
                (xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten()
            }),
            (ColumnValues::F32(x), ColumnValues::F32(y)) => mapped_orders(n, &map, |i| {
                (xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten()
            }),
            (ColumnValues::Str(x), ColumnValues::Str(y)) => mapped_orders(n, &map, |i| {
                let (p, q) = (li(i), ri(i));
                // SAFETY: `p` / `q` are rows of their columns: `i < n` and the
                // operands were checked to pair `n` rows (or to be one cell).
                (xv.is_valid(p) && yv.is_valid(q)).then(|| unsafe { x.get_unchecked(p).cmp(y.get_unchecked(q)) })
            }),
            (ColumnValues::Datetime(x), ColumnValues::Datetime(y)) => mapped_orders(n, &map, |i| {
                let (p, q) = (li(i), ri(i));
                (xv.is_valid_in_bounds(p) && yv.is_valid_in_bounds(q)).then(|| x[p].cmp(&y[q]))
            }),
            (ColumnValues::Bool(x), ColumnValues::Bool(y)) => mapped_orders(n, &map, |i| {
                (xv.is_valid(li(i)) && yv.is_valid(ri(i))).then(|| x[li(i)].cmp(&y[ri(i)]))
            }),
            _ if numeric_like(a) && numeric_like(b) => match (a.dtype().is_float(), b.dtype().is_float()) {
                (true, true) => mapped_orders(n, &map, |i| a.valid_float_at(li(i)).zip(b.valid_float_at(ri(i))).and_then(|(x, y)| x.partial_cmp(&y))),
                (false, false) => mapped_orders(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| a.get_i64(li(i)).cmp(&b.get_i64(ri(i))))
                }),
                (false, true) => mapped_orders(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| cmp_i64_f64(a.get_i64(li(i)), b.get_f64(ri(i)))).flatten()
                }),
                (true, false) => mapped_orders(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i)))
                        .then(|| cmp_i64_f64(b.get_i64(ri(i)), a.get_f64(li(i))).map(Ordering::reverse))
                        .flatten()
                }),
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
    /// place; a narrower integer or bool column is widened into one buffer.
    fn i64_values(&self) -> Result<Cow<'_, [i64]>> {
        Ok(match &self.data {
            ColumnValues::I64(v) => Cow::Borrowed(v.as_slice()),
            ColumnValues::I32(v) => Cow::Owned(map_rows(v, i64::from)?),
            ColumnValues::Bool(v) => Cow::Owned(map_rows(v, i64::from)?),
            _ => Cow::Owned(self.as_i64_vec()?),
        })
    }

    /// The values as `i32` (an `I32` column in place, a bool column as 0 / 1).
    fn i32_values(&self) -> Result<Cow<'_, [i32]>> {
        Ok(match &self.data {
            ColumnValues::I32(v) => Cow::Borrowed(v.as_slice()),
            ColumnValues::Bool(v) => Cow::Owned(map_rows(v, i32::from)?),
            _ => Cow::Owned(self.as_i32_vec()?),
        })
    }
}

/// `f` of every row into an exactly sized buffer.
fn map_rows<T: Copy, U>(values: &[T], f: impl Fn(T) -> U) -> Result<Vec<U>> {
    let mut out = crate::reserve_rows(values.len(), "column values")?;
    out.extend(values.iter().map(|&x| f(x)));
    Ok(out)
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
