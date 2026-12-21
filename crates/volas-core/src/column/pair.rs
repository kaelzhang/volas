//! Row pairing for the binary column kernels: two equal-length columns, or one
//! column with a one-row cell on either side that every row reads in place.

use super::*;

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

    /// Whether integer floor division of this pair meets a present zero divisor
    /// of a present dividend, which promotes the whole result to float64.
    pub(super) fn zero_divisor(&self) -> bool {
        let (l, r) = (self.left, self.right);
        let numeric = |c: &Column| c.dtype().is_numeric() || c.dtype() == DType::Bool;
        if !(numeric(l) && numeric(r) && matches!(binary_supertype(l.dtype(), r.dtype()), DType::I64 | DType::I32)) {
            return false;
        }
        let n = self.rows;
        let zero = |c: &Column, i: usize| c.is_valid_in_bounds(i) && c.get_i64(i) == 0;
        match self.cell {
            Some(CellSide::Right) => zero(r, 0) && (0..n).any(|i| l.is_valid_in_bounds(i)),
            Some(CellSide::Left) => l.is_valid_in_bounds(0) && (0..n).any(|i| zero(r, i)),
            None => (0..n).any(|i| l.is_valid_in_bounds(i) && zero(r, i)),
        }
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
