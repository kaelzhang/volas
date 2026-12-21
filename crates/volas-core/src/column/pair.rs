//! Row pairing for the binary column kernels: two equal-length columns, or one
//! column with a one-row cell on either side that every row reads in place.

use super::*;
use super::ops::{float_floordiv, float_floordiv_slice_in, mapped_orders_in, with_float_binop};
use crate::materialization::{AdmittedVec, AllocSink, BudgetScope};

enum SliceOrAdmitted<'a, T> {
    Borrowed(&'a [T]),
    Owned(AdmittedVec<T>),
}

impl<T> SliceOrAdmitted<'_, T> {
    fn reclaim(self, _sink: &mut AllocSink<'_, '_>) -> Result<()> {
        drop(self);
        Ok(())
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
    fn floats_in<T: Copy, U: Default>(
        &self,
        a: &[T],
        b: &[T],
        valid: &Validity,
        paired: impl FnOnce(&[T], &[T], &mut AllocSink<'_, '_>) -> Result<AdmittedVec<U>>,
        f: impl Fn(T, T) -> U,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<AdmittedVec<U>> {
        if valid.has_nulls() {
            return with_rows!(self, |li, ri| {
                stats::collect_rows(
                    (0..self.rows).map(|i| {
                        if valid.is_valid_in_bounds(i) { f(a[li(i)], b[ri(i)]) } else { U::default() }
                    }),
                    sink,
                )
            });
        }
        match self.cell {
            None => paired(a, b, sink),
            Some(CellSide::Right) => map_rows_in(a, |x| f(x, b[0]), sink),
            Some(CellSide::Left) => map_rows_in(b, |y| f(a[0], y), sink),
        }
    }

    /// IEEE `+ - *`, with the operator chosen once outside the row loop.
    fn float_binary_in<T>(
        &self,
        a: &[T],
        b: &[T],
        op: BinOp,
        valid: &Validity,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<AdmittedVec<T>>
    where
        T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
    {
        with_float_binop!(op, apply => self.paired_values_in(a, b, valid, apply, sink))
    }

    fn paired_values_in<T: Copy, U: Default>(
        &self,
        a: &[T],
        b: &[T],
        valid: &Validity,
        f: impl Fn(T, T) -> U,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<AdmittedVec<U>> {
        self.floats_in(a, b, valid, |a, b, sink| float_output_in(a, b, &f, sink), &f, sink)
    }

    /// Fast-path validity when at most one side has nulls (or one side is a scalar cell).
    pub(super) fn simple_nulls(&self) -> Validity {
        let (column, cell) = match self.cell {
            None => {
                let a = self.left.validity();
                let b = self.right.validity();
                if !a.has_nulls() {
                    return b.clone();
                }
                if !b.has_nulls() {
                    return a.clone();
                }
                unreachable!("simple_nulls called when both column sides have nulls")
            }
            Some(CellSide::Left) => (self.right, self.left),
            Some(CellSide::Right) => (self.left, self.right),
        };
        if cell.is_valid(0) {
            column.validity().clone()
        } else {
            Validity::missing_prefix(self.rows, self.rows)
        }
    }

    pub(super) fn nulls_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<Validity> {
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
                return Validity::from_flags_in(
                    (0..self.rows).map(|i| a.is_valid_in_bounds(i) && b.is_valid_in_bounds(i)),
                    false,
                    sink,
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
    fn checked_in<T: Numeric>(
        &self,
        a: &[T],
        b: &[T],
        op: BinOp,
        valid: &Validity,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<AdmittedVec<T>> {
        with_rows!(self, |li, ri| {
            binary_kernel_in(self.rows, |i| (a[li(i)], b[ri(i)]), op, valid, sink)
        })
    }

    pub(super) fn arithmetic(&self, op: ArithOp, dtype: DType, scope: &mut BudgetScope<'_>) -> Result<Column> {
        use crate::materialization::{AllocLayout, AllocPlan, BufferLayout, ValidityLayout, VecLayout};
        struct ArithLayout<'a> {
            pair: Pair<'a>,
            op: ArithOp,
            dtype: DType,
        }
        impl AllocLayout for ArithLayout<'_> {
            type Output = Column;
            fn exact_bytes(&self) -> Result<u128> {
                let (l, r) = (self.pair.left, self.pair.right);
                let mut plan = AllocPlan::empty();
                if self.pair.cell.is_none() && l.has_missing() && r.has_missing() {
                    plan.output(ValidityLayout::new(self.pair.rows))?;
                }
                match (self.op, self.dtype, &l.data, &r.data) {
                    (ArithOp::Bin(_), DType::I64, _, _)
                    | (ArithOp::FloorDiv, DType::I64 | DType::I32, _, _) => {
                        if l.as_i64().is_none() {
                            plan.output(VecLayout::<i64>::new(l.len()))?;
                        }
                        if r.as_i64().is_none() {
                            plan.output(VecLayout::<i64>::new(r.len()))?;
                        }
                    }
                    (ArithOp::Bin(_), DType::I32, _, _) => {
                        if !matches!(l.data, ColumnValues::I32(_)) {
                            plan.output(VecLayout::<i32>::new(l.len()))?;
                        }
                        if !matches!(r.data, ColumnValues::I32(_)) {
                            plan.output(VecLayout::<i32>::new(r.len()))?;
                        }
                    }
                    (ArithOp::Div, DType::F64, ColumnValues::F32(_), ColumnValues::F32(_)) => {}
                    (_, DType::F64, _, _) => {
                        if l.as_f64().is_none() {
                            plan.output(VecLayout::<f64>::new(l.len()))?;
                        }
                        if r.as_f64().is_none() {
                            plan.output(VecLayout::<f64>::new(r.len()))?;
                        }
                    }
                    _ => {}
                }
                match self.dtype {
                    DType::Bool => { plan.output(BufferLayout::<bool>::new(self.pair.rows))?; }
                    DType::I32 => { plan.output(BufferLayout::<i32>::new(self.pair.rows))?; }
                    DType::I64 => { plan.output(BufferLayout::<i64>::new(self.pair.rows))?; }
                    DType::F32 => { plan.output(BufferLayout::<f32>::new(self.pair.rows))?; }
                    _ => { plan.output(BufferLayout::<f64>::new(self.pair.rows))?; }
                }
                Ok(plan.peak_bytes())
            }
            fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
                self.pair.arithmetic_in(self.op, self.dtype, sink)
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(ArithLayout { pair: *self, op, dtype })?;
        let funded = plan.fund(scope, "column values", self.rows)?;
        funded.alloc(tok)
    }

    pub(super) fn arithmetic_in(
        &self,
        op: ArithOp,
        dtype: DType,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Column> {
        let (l, r) = (self.left, self.right);
        let valid = self.nulls_in(sink)?;
        match (op, dtype, &l.data, &r.data) {
            (ArithOp::Bin(op), DType::Bool, ColumnValues::Bool(a), ColumnValues::Bool(b)) => {
                let values = match op {
                    BinOp::Add => self.paired_values_in(a, b, &valid, |x, y| x || y, sink)?,
                    BinOp::Mul => self.paired_values_in(a, b, &valid, |x, y| x && y, sink)?,
                    BinOp::Sub => unreachable!("Boolean subtraction is rejected before arithmetic"),
                };
                Ok(Column { data: ColumnValues::Bool(sink.buffer(values)?), validity: valid })
            }
            (ArithOp::Bin(op), DType::I64, _, _) => {
                let left = l.i64_values_in(sink)?;
                let right = r.i64_values_in(sink)?;
                let out = self.checked_in(&left, &right, op, &valid, sink)?;
                left.reclaim(sink)?;
                right.reclaim(sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(out)?), validity: valid })
            }
            (ArithOp::Bin(op), DType::I32, _, _) => {
                let left = l.i32_values_in(sink)?;
                let right = r.i32_values_in(sink)?;
                let out = self.checked_in(&left, &right, op, &valid, sink)?;
                left.reclaim(sink)?;
                right.reclaim(sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(out)?), validity: valid })
            }
            (ArithOp::FloorDiv, DType::I64 | DType::I32, _, _) => self.integer_floordiv_in(dtype, valid, sink),
            (ArithOp::Bin(op), DType::F32, ColumnValues::F32(a), ColumnValues::F32(b)) => {
                let values = self.float_binary_in(a, b, op, &valid, sink)?;
                Column::from_f32_buffer(sink.buffer(values)?, valid)
            }
            (ArithOp::Div, DType::F64, ColumnValues::F32(a), ColumnValues::F32(b)) => {
                let values = self.paired_values_in(a, b, &valid, |x, y| f64::from(x) / f64::from(y), sink)?;
                Column::from_f64_buffer(sink.buffer(values)?, valid)
            }
            (_, DType::F64, _, _) => {
                let (left, right) = self.float64_operands_in(op, &valid, sink)?;
                let values = match op {
                    ArithOp::Bin(op) => self.float_binary_in(&left, &right, op, &valid, sink)?,
                    ArithOp::Div => self.paired_values_in(&left, &right, &valid, std::ops::Div::div, sink)?,
                    ArithOp::FloorDiv => self.floats_in(&left, &right, &valid, float_floordiv_slice_in, float_floordiv, sink)?,
                };
                left.reclaim(sink)?;
                right.reclaim(sink)?;
                Column::from_f64_buffer(sink.buffer(values)?, valid)
            }
            _ => unreachable!("arithmetic output dtype was validated"),
        }
    }

    fn float64_operands_in(
        &self,
        op: ArithOp,
        valid: &Validity,
        sink: &mut AllocSink<'_, '_>,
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
            Ok(SliceOrAdmitted::Owned(stats::collect_rows(
                (0..rows).map(|i| if present(i) { column.get_f64(i) } else { 0.0 }),
                sink,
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

    fn integer_floordiv_in(
        &self,
        dtype: DType,
        valid: Validity,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Column> {
        let n = self.rows;
        let (a, b) = (self.left.i64_values_in(sink)?, self.right.i64_values_in(sink)?);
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
                let values = stats::try_collect(
                    n,
                    (0..n).map(|i| i32::try_from(quotient(i)?).map_err(|_| fail())),
                    sink,
                )?;
                a.reclaim(sink)?;
                b.reclaim(sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(values)?), validity: valid })
            } else {
                let values = stats::try_collect(n, (0..n).map(quotient), sink)?;
                a.reclaim(sink)?;
                b.reclaim(sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(values)?), validity: valid })
            }
        })
    }

    pub(super) fn check_comparable(&self) -> Result<()> {
        check_comparable_dtypes(self.left.dtype(), self.right.dtype())
    }

    pub(super) fn for_each_order(&self, mut emit: impl FnMut(Option<Ordering>)) {
        let (a, b, n) = (self.left, self.right, self.rows);
        let (xv, yv) = (&a.validity, &b.validity);
        let numeric_like = |c: &Column| c.dtype().is_numeric() || matches!(c.data, ColumnValues::Bool(_));
        with_rows!(self, |li, ri| match (&a.data, &b.data) {
            (ColumnValues::F64(x), ColumnValues::F64(y)) => {
                for i in 0..n {
                    emit((xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten());
                }
            }
            (ColumnValues::F32(x), ColumnValues::F32(y)) => {
                for i in 0..n {
                    emit((xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten());
                }
            }
            (ColumnValues::Str(x), ColumnValues::Str(y)) => {
                for i in 0..n {
                    let (p, q) = (li(i), ri(i));
                    emit((xv.is_valid(p) && yv.is_valid(q)).then(|| unsafe { x.get_unchecked(p).cmp(y.get_unchecked(q)) }));
                }
            }
            (ColumnValues::Datetime(x), ColumnValues::Datetime(y)) => {
                for i in 0..n {
                    let (p, q) = (li(i), ri(i));
                    emit((xv.is_valid_in_bounds(p) && yv.is_valid_in_bounds(q)).then(|| x[p].cmp(&y[q])));
                }
            }
            (ColumnValues::Bool(x), ColumnValues::Bool(y)) => {
                for i in 0..n {
                    emit((xv.is_valid(li(i)) && yv.is_valid(ri(i))).then(|| x[li(i)].cmp(&y[ri(i)])));
                }
            }
            _ if numeric_like(a) && numeric_like(b) => match (a.dtype().is_float(), b.dtype().is_float()) {
                (true, true) => for i in 0..n { emit(a.valid_float_at(li(i)).zip(b.valid_float_at(ri(i))).and_then(|(x, y)| x.partial_cmp(&y))); },
                (false, false) => for i in 0..n { emit((a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| a.get_i64(li(i)).cmp(&b.get_i64(ri(i))))); },
                (false, true) => for i in 0..n { emit((a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| cmp_i64_f64(a.get_i64(li(i)), b.get_f64(ri(i)))).flatten()); },
                (true, false) => for i in 0..n { emit((a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| cmp_i64_f64(b.get_i64(ri(i)), a.get_f64(li(i))).map(Ordering::reverse)).flatten()); },
            },
            _ => unreachable!("comparable dtypes checked before for_each_order"),
        });
    }

    /// The exact order of every row pair, mapped to its final representation
    /// (see [`Column::order_rows`]).
    pub(super) fn map_order_rows_in<T>(
        &self,
        map: impl Fn(Option<Ordering>) -> T,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<AdmittedVec<T>> {
        if self.cell.is_none() {
            self.left.require_same_len(self.right)?;
        }
        let (a, b, n) = (self.left, self.right, self.rows);
        let (xv, yv) = (&a.validity, &b.validity);
        let numeric_like = |c: &Column| c.dtype().is_numeric() || matches!(c.data, ColumnValues::Bool(_));
        with_rows!(self, |li, ri| match (&a.data, &b.data) {
            (ColumnValues::F64(x), ColumnValues::F64(y)) => mapped_orders_in(n, &map, |i| {
                (xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten()
            }, sink),
            (ColumnValues::F32(x), ColumnValues::F32(y)) => mapped_orders_in(n, &map, |i| {
                (xv.is_valid_in_bounds(li(i)) && yv.is_valid_in_bounds(ri(i))).then(|| x[li(i)].partial_cmp(&y[ri(i)])).flatten()
            }, sink),
            (ColumnValues::Str(x), ColumnValues::Str(y)) => mapped_orders_in(n, &map, |i| {
                let (p, q) = (li(i), ri(i));
                // SAFETY: `p` / `q` are rows of their columns: `i < n` and the
                // operands were checked to pair `n` rows (or to be one cell).
                (xv.is_valid(p) && yv.is_valid(q)).then(|| unsafe { x.get_unchecked(p).cmp(y.get_unchecked(q)) })
            }, sink),
            (ColumnValues::Datetime(x), ColumnValues::Datetime(y)) => mapped_orders_in(n, &map, |i| {
                let (p, q) = (li(i), ri(i));
                (xv.is_valid_in_bounds(p) && yv.is_valid_in_bounds(q)).then(|| x[p].cmp(&y[q]))
            }, sink),
            (ColumnValues::Bool(x), ColumnValues::Bool(y)) => mapped_orders_in(n, &map, |i| {
                (xv.is_valid(li(i)) && yv.is_valid(ri(i))).then(|| x[li(i)].cmp(&y[ri(i)]))
            }, sink),
            _ if numeric_like(a) && numeric_like(b) => match (a.dtype().is_float(), b.dtype().is_float()) {
                (true, true) => mapped_orders_in(n, &map, |i| a.valid_float_at(li(i)).zip(b.valid_float_at(ri(i))).and_then(|(x, y)| x.partial_cmp(&y)), sink),
                (false, false) => mapped_orders_in(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| a.get_i64(li(i)).cmp(&b.get_i64(ri(i))))
                }, sink),
                (false, true) => mapped_orders_in(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i))).then(|| cmp_i64_f64(a.get_i64(li(i)), b.get_f64(ri(i)))).flatten()
                }, sink),
                (true, false) => mapped_orders_in(n, &map, |i| {
                    (a.is_valid(li(i)) && b.is_valid(ri(i)))
                        .then(|| cmp_i64_f64(b.get_i64(ri(i)), a.get_f64(li(i))).map(Ordering::reverse))
                        .flatten()
                }, sink),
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
    fn i64_values_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<SliceOrAdmitted<'_, i64>> {
        Ok(match &self.data {
            ColumnValues::I64(v) => SliceOrAdmitted::Borrowed(v.as_slice()),
            ColumnValues::I32(v) => SliceOrAdmitted::Owned(map_rows_in(v, i64::from, sink)?),
            ColumnValues::Bool(v) => SliceOrAdmitted::Owned(map_rows_in(v, i64::from, sink)?),
            _ => unreachable!("integer arithmetic operands are I64, I32, or Bool"),
        })
    }

    /// The values as `i32` (an `I32` column in place, a bool column as 0 / 1).
    fn i32_values_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<SliceOrAdmitted<'_, i32>> {
        Ok(match &self.data {
            ColumnValues::I32(v) => SliceOrAdmitted::Borrowed(v.as_slice()),
            ColumnValues::Bool(v) => SliceOrAdmitted::Owned(map_rows_in(v, i32::from, sink)?),
            _ => unreachable!("i32 arithmetic operands are I32 or Bool"),
        })
    }
}

/// `f` of every row into an exactly sized buffer carved from `sink`.
fn map_rows_in<T: Copy, U>(
    values: &[T],
    f: impl Fn(T) -> U,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<U>> {
    let mut out = sink.vec::<U>(values.len())?;
    for &x in values {
        out.push_reserved(f(x));
    }
    Ok(out)
}

/// Apply a typed operation to paired dense values carved from `sink`.
pub(super) fn float_output_in<T: Copy, U>(
    a: &[T],
    b: &[T],
    f: impl Fn(T, T) -> U,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<U>> {
    let mut out = sink.vec::<U>(a.len())?;
    for (&x, &y) in a.iter().zip(b) {
        out.push_reserved(f(x, y));
    }
    Ok(out)
}

/// Checked element-wise `Add` / `Sub` / `Mul` carved from `sink`.
fn binary_kernel_in<T: Numeric>(
    n: usize,
    pair_at: impl Fn(usize) -> (T, T),
    op: BinOp,
    valid: &Validity,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    type Op<T> = fn(T, T) -> Option<T>;
    let (f, name): (Op<T>, &str) = match op {
        BinOp::Add => (T::checked_add, "`+`"),
        BinOp::Sub => (T::checked_sub, "`-`"),
        BinOp::Mul => (T::checked_mul, "`*`"),
    };
    let dense = !valid.has_nulls();
    stats::try_collect(
        n,
        (0..n).map(|i| {
            if dense || valid.is_valid_in_bounds(i) {
                let (x, y) = pair_at(i);
                f(x, y).ok_or_else(|| overflow(T::DTYPE, name))
            } else {
                Ok(T::ZERO)
            }
        }),
        sink,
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
