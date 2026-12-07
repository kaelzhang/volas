//! Row pairing for the binary column kernels: two equal-length columns, or one
//! column with a one-row cell on either side that every row reads in place.

use std::borrow::Cow;

use super::*;
use super::ops::{float_floordiv, float_floordiv_slice, mapped_orders};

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

    /// The left row output row `i` reads.
    pub(super) fn left_row(&self) -> impl Fn(usize) -> usize {
        let cell = self.cell == Some(CellSide::Left);
        move |i| if cell { 0 } else { i }
    }

    /// The right row output row `i` reads.
    pub(super) fn right_row(&self) -> impl Fn(usize) -> usize {
        let cell = self.cell == Some(CellSide::Right);
        move |i| if cell { 0 } else { i }
    }

    /// A homogeneous float result: the row-paired slice kernel, or `f` against
    /// the cell for every row of the column.
    pub(super) fn floats<T: Copy, U>(
        &self,
        a: &[T],
        b: &[T],
        paired: impl FnOnce(&[T], &[T]) -> Vec<U>,
        f: impl Fn(T, T) -> U,
    ) -> Vec<U> {
        match self.cell {
            None => paired(a, b),
            Some(CellSide::Right) => map_rows(a, |x| f(x, b[0])),
            Some(CellSide::Left) => map_rows(b, |y| f(a[0], y)),
        }
    }

    /// IEEE `+ - *`, with the operator chosen once outside the row loop.
    fn float_binary<T>(&self, a: &[T], b: &[T], op: BinOp) -> Vec<T>
    where
        T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
    {
        match op {
            BinOp::Add => self.floats(a, b, |a, b| float_slice_kernel(a, b, op), |x, y| x + y),
            BinOp::Sub => self.floats(a, b, |a, b| float_slice_kernel(a, b, op), |x, y| x - y),
            BinOp::Mul => self.floats(a, b, |a, b| float_slice_kernel(a, b, op), |x, y| x * y),
        }
    }

    /// Present only where both operands are: the missing-value rule for a
    /// dtype-preserving binary op. A present cell keeps the column's validity; a
    /// missing cell makes every row missing.
    fn nulls(&self) -> Result<Validity> {
        let (column, cell) = match self.cell {
            None => {
                let a = self.left.validity().cloned().unwrap_or_default();
                let b = self.right.validity().cloned().unwrap_or_default();
                return a.and(&b);
            }
            Some(CellSide::Left) => (self.right, self.left),
            Some(CellSide::Right) => (self.left, self.right),
        };
        if cell.is_valid(0) {
            Ok(column.validity().cloned().unwrap_or_default())
        } else {
            Validity::from_valid_iter(self.rows, std::iter::repeat_n(false, self.rows))
        }
    }

    /// Checked integer (or plain float) arithmetic over the present rows.
    fn checked<T: Numeric>(&self, a: &[T], b: &[T], op: BinOp, valid: &Validity) -> Result<Vec<T>> {
        let n = self.rows;
        match self.cell {
            None => binary_kernel(n, a.iter().copied().zip(b.iter().copied()), op, valid),
            Some(CellSide::Right) => binary_kernel(n, a.iter().map(|&x| (x, b[0])), op, valid),
            Some(CellSide::Left) => binary_kernel(n, b.iter().map(|&y| (a[0], y)), op, valid),
        }
    }

    /// `+ - *` (see [`Column::binary`]).
    pub(super) fn binary(&self, op: BinOp, both_bool: bool) -> Result<Column> {
        let (l, r) = (self.left, self.right);
        match (&l.data, &r.data) {
            (ColumnData::F64(a), ColumnData::F64(b)) => return Ok(Column::f64(self.float_binary(a, b, op))),
            (ColumnData::F32(a), ColumnData::F32(b)) => return Ok(Column::f32(self.float_binary(a, b, op))),
            _ => {}
        }
        if both_bool {
            let (ColumnData::Bool(a, _), ColumnData::Bool(b, _)) = (&l.data, &r.data) else { unreachable!("two bool operands") };
            let values = match op {
                BinOp::Add => self.floats(a, b, |a, b| float_output(a, b, |x, y| x || y), |x, y| x || y),
                BinOp::Mul => self.floats(a, b, |a, b| float_output(a, b, |x, y| x && y), |x, y| x && y),
                BinOp::Sub => {
                    return Err(VolasError::DType(
                        "the `-` operator is not supported for bool columns (use `^`)".into(),
                    ))
                }
            };
            return Ok(Column::bool_masked(values, self.nulls()?));
        }
        match binary_supertype(l.dtype(), r.dtype()) {
            DType::I64 => {
                let nulls = self.nulls()?;
                let out = self.checked(&l.i64_values()?, &r.i64_values()?, op, &nulls)?;
                Ok(Column::i64_masked(out, nulls))
            }
            DType::I32 => {
                let nulls = self.nulls()?;
                let out = self.checked(&l.i32_values()?, &r.i32_values()?, op, &nulls)?;
                Ok(Column::i32_masked(out, nulls))
            }
            _ => {
                let (a, b) = (l.f64_domain("arithmetic")?, r.f64_domain("arithmetic")?);
                Ok(Column::f64(self.checked(&a, &b, op, &Validity::dense()).expect("float arithmetic never overflows")))
            }
        }
    }

    /// True division (see [`Column::div`]).
    pub(super) fn div(&self, both_bool: bool) -> Result<Column> {
        let (l, r) = (self.left, self.right);
        match (&l.data, &r.data) {
            (ColumnData::F64(a), ColumnData::F64(b)) => {
                return Ok(Column::f64(self.floats(a, b, |a, b| float_output(a, b, |x, y| x / y), |x, y| x / y)));
            }
            (ColumnData::F32(a), ColumnData::F32(b)) => {
                // True division has always widened BOTH operands before dividing.
                let wide = |x: f32, y: f32| x as f64 / y as f64;
                return Ok(Column::f64(self.floats(a, b, |a, b| float_output(a, b, wide), wide)));
            }
            _ => {}
        }
        if both_bool {
            return Err(VolasError::DType("division is not supported between two bool columns".into()));
        }
        let (a, b) = (l.f64_domain("`/`")?, r.f64_domain("`/`")?);
        Ok(Column::f64(self.floats(&a, &b, |a, b| float_output(a, b, |x, y| x / y), |x, y| x / y)))
    }

    /// Floor division (see [`Column::floordiv`]); the float64 `F64 // F64` pair
    /// is handled by the caller before the numeric checks.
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
            None => (0..n).any(|i| zero(r, i) && l.is_valid_in_bounds(i)),
        }
    }

    /// Floor division; `zero_divisor` is [`zero_divisor`](Self::zero_divisor)'s
    /// answer, found by the plan.
    pub(super) fn floordiv(&self, both_bool: bool, zero_divisor: bool) -> Result<Column> {
        if both_bool {
            return Err(VolasError::DType("floor division is not supported between two bool columns".into()));
        }
        let (l, r) = (self.left, self.right);
        let n = self.rows;
        let st = binary_supertype(l.dtype(), r.dtype());
        if !matches!(st, DType::I64 | DType::I32) || zero_divisor {
            let (a, b) = (l.f64_domain("`//`")?, r.f64_domain("`//`")?);
            return Ok(Column::f64(self.floats(&a, &b, float_floordiv_slice, float_floordiv)));
        }
        let (a, b) = (l.i64_values()?, r.i64_values()?);
        // exact i64 floor division (the divisor is non-zero where present); NA
        // positions hold a 0 placeholder, masked by the result validity.
        // `MIN // -1` overflows its dtype, at i64 or at i32.
        let fail = || overflow(st, "`//`");
        with_rows!(self, |li, ri| {
            let present = |i: usize| l.is_valid(li(i)) && r.is_valid(ri(i));
            let quotient = |i: usize| ifloordiv(a[li(i)], b[ri(i)]).ok_or_else(fail);
            let val = Validity::from_valid_iter(n, (0..n).map(present))?;
            // i32 // i32 stays i32; any i64 operand widens to i64.
            Ok(if st == DType::I32 {
                let narrow = |i| if present(i) { quotient(i).and_then(|q| i32::try_from(q).map_err(|_| fail())) } else { Ok(0) };
                Column::i32_masked(stats::try_collect(n, (0..n).map(narrow))?, val)
            } else {
                let wide = |i| if present(i) { quotient(i) } else { Ok(0) };
                Column::i64_masked(stats::try_collect(n, (0..n).map(wide))?, val)
            })
        })
    }

    /// The exact order of every row pair, mapped to its final representation
    /// (see [`Column::order_rows`]).
    pub(super) fn map_order_rows<T>(&self, map: impl Fn(Option<Ordering>) -> T) -> Result<Vec<T>> {
        if self.cell.is_none() {
            self.left.require_same_len(self.right)?;
        }
        let (a, b, n) = (self.left, self.right, self.rows);
        let numeric_like = |c: &Column| c.dtype().is_numeric() || matches!(c, Column { data: ColumnData::Bool(..) });
        with_rows!(self, |li, ri| Ok(match (&a.data, &b.data) {
            (ColumnData::F64(x), ColumnData::F64(y)) => mapped_orders(n, &map, |i| x[li(i)].partial_cmp(&y[ri(i)])),
            (ColumnData::F32(x), ColumnData::F32(y)) => mapped_orders(n, &map, |i| x[li(i)].partial_cmp(&y[ri(i)])),
            (ColumnData::Str(x, xv), ColumnData::Str(y, yv)) => mapped_orders(n, &map, |i| {
                let (p, q) = (li(i), ri(i));
                // SAFETY: `p` / `q` are rows of their columns: `i < n` and the
                // operands were checked to pair `n` rows (or to be one cell).
                (xv.is_valid(p) && yv.is_valid(q)).then(|| unsafe { x.get_unchecked(p).cmp(y.get_unchecked(q)) })
            }),
            (ColumnData::Datetime(x), ColumnData::Datetime(y)) => mapped_orders(n, &map, |i| {
                let (p, q) = (x[li(i)], y[ri(i)]);
                (p != i64::MIN && q != i64::MIN).then(|| p.cmp(&q))
            }),
            (ColumnData::Bool(x, xv), ColumnData::Bool(y, yv)) => mapped_orders(n, &map, |i| {
                (xv.is_valid(li(i)) && yv.is_valid(ri(i))).then(|| x[li(i)].cmp(&y[ri(i)]))
            }),
            _ if numeric_like(a) && numeric_like(b) => match (a.dtype().is_float(), b.dtype().is_float()) {
                (true, true) => mapped_orders(n, &map, |i| a.get_f64(li(i)).partial_cmp(&b.get_f64(ri(i)))),
                (false, false) => mapped_orders(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| a.get_i64(li(i)).cmp(&b.get_i64(ri(i))))
                }),
                (false, true) => mapped_orders(n, &map, |i| {
                    a.is_valid(li(i)).then(|| cmp_i64_f64(a.get_i64(li(i)), b.get_f64(ri(i)))).flatten()
                }),
                (true, false) => mapped_orders(n, &map, |i| {
                    b.is_valid(ri(i))
                        .then(|| cmp_i64_f64(b.get_i64(ri(i)), a.get_f64(li(i))).map(Ordering::reverse))
                        .flatten()
                }),
            },
            _ => {
                return Err(VolasError::DType(format!(
                    "cannot compare a {} column with a {} column",
                    a.dtype(),
                    b.dtype()
                )))
            }
        }))
    }
}

impl Column {
    /// The values as `i64` for an integer operation: an `I64` column is read in
    /// place; a narrower integer or bool column is widened into one buffer.
    fn i64_values(&self) -> Result<Cow<'_, [i64]>> {
        Ok(match &self.data {
            ColumnData::I64(v, _) => Cow::Borrowed(v.as_slice()),
            ColumnData::I32(v, _) => Cow::Owned(map_rows(v, i64::from)),
            ColumnData::Bool(v, _) => Cow::Owned(map_rows(v, i64::from)),
            _ => Cow::Owned(self.as_i64_vec()?),
        })
    }

    /// The values as `i32` (an `I32` column in place, a bool column as 0 / 1).
    fn i32_values(&self) -> Result<Cow<'_, [i32]>> {
        Ok(match &self.data {
            ColumnData::I32(v, _) => Cow::Borrowed(v.as_slice()),
            ColumnData::Bool(v, _) => Cow::Owned(map_rows(v, i32::from)),
            _ => Cow::Owned(self.as_i32_vec()?),
        })
    }
}

/// `f` of every row into an exactly sized buffer.
fn map_rows<T: Copy, U>(values: &[T], f: impl Fn(T) -> U) -> Vec<U> {
    let mut out = Vec::with_capacity(values.len());
    out.extend(values.iter().map(|&x| f(x)));
    out
}
