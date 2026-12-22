//! AR7 quantized-reservation binary arithmetic, comparison, and bitwise
//! kernels on [`Column`].

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, MemoryBudget, MemoryReservation,
};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::numeric::{in_f64_domain, outside_f64_domain, overflow, Numeric};
use crate::validity::Validity;
use crate::{ArithOp, BinOp, BoolOp, CmpOp, Operand};

use super::funded::{drop_and_shrink_vec, finish_vec_buffer};
use super::kernels::{ifloordiv, kleene};
use super::ops::{
    arithmetic_dtype, float_floordiv, integer_bitwise, with_float_binop, ArithmeticMode,
    BitwisePair, BitwiseSlice,
};
use super::pair::{CellSide, Pair};
use super::{Column, ColumnValues};

macro_rules! with_pair_rows {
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

fn require_operand_rows(rows: usize, operand: Operand<'_>) -> Result<()> {
    match operand {
        Operand::Column(column) => {
            if column.len() == rows {
                Ok(())
            } else {
                Err(VolasError::Shape(format!(
                    "operands have unequal lengths: {rows} vs {}",
                    column.len()
                )))
            }
        }
        Operand::Cell { cell, .. } if cell.len() == 1 => Ok(()),
        Operand::Cell { cell, .. } => Err(VolasError::Shape(format!(
            "a cell operand has one row, not {}",
            cell.len()
        ))),
    }
}

fn pair_nulls_funded(
    pair: &Pair<'_>,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> Result<Validity> {
    if pair.cell.is_none() && pair.left.has_missing() && pair.right.has_missing() {
        let a = pair.left.validity();
        let b = pair.right.validity();
        return Validity::try_from_flags_funded(
            (0..pair.rows).map(|i| a.is_valid_in_bounds(i) && b.is_valid_in_bounds(i)),
            res,
        );
    }
    let mut v = pair.simple_nulls();
    v.admit_on(budget, "column values")?;
    Ok(v)
}

#[inline]
fn read_i32_operand(col: &Column, i: usize) -> i32 {
    match &col.data {
        ColumnValues::I32(v) => v[i],
        ColumnValues::Bool(v) => i32::from(v[i]),
        _ => unreachable!("i32 arithmetic operands are I32 or Bool"),
    }
}

#[inline(always)]
fn fill_slice_pair<T: Copy + Default>(
    out: &mut Vec<T>,
    a: &[T],
    b: &[T],
    cell: Option<CellSide>,
    rows: usize,
    valid: Option<&Validity>,
    op: impl Fn(T, T) -> T,
) {
    if rows == 0 {
        return;
    }
    let dst = &mut out.spare_capacity_mut()[..rows];
    match (valid, cell) {
        (None, None) => {
            for ((slot, &x), &y) in dst.iter_mut().zip(&a[..rows]).zip(&b[..rows]) {
                slot.write(op(x, y));
            }
        }
        (None, Some(CellSide::Left)) => {
            let x = a[0];
            for (slot, &y) in dst.iter_mut().zip(&b[..rows]) {
                slot.write(op(x, y));
            }
        }
        (None, Some(CellSide::Right)) => {
            let y = b[0];
            for (slot, &x) in dst.iter_mut().zip(&a[..rows]) {
                slot.write(op(x, y));
            }
        }
        (Some(v), None) => {
            for (i, ((slot, &x), &y)) in
                dst.iter_mut().zip(&a[..rows]).zip(&b[..rows]).enumerate()
            {
                slot.write(if v.is_valid_in_bounds(i) { op(x, y) } else { T::default() });
            }
        }
        (Some(v), Some(CellSide::Left)) => {
            let x = a[0];
            for (i, (slot, &y)) in dst.iter_mut().zip(&b[..rows]).enumerate() {
                slot.write(if v.is_valid_in_bounds(i) { op(x, y) } else { T::default() });
            }
        }
        (Some(v), Some(CellSide::Right)) => {
            let y = b[0];
            for (i, (slot, &x)) in dst.iter_mut().zip(&a[..rows]).enumerate() {
                slot.write(if v.is_valid_in_bounds(i) { op(x, y) } else { T::default() });
            }
        }
    }
    // SAFETY: every element in `dst[..rows]` was initialized above.
    unsafe { out.set_len(rows) };
}

#[inline(always)]
fn fill_dense_cmp<T: Copy + PartialOrd>(
    out: &mut Vec<bool>,
    a: &[T],
    b: &[T],
    cell: Option<CellSide>,
    rows: usize,
    op: CmpOp,
) {
    if rows == 0 {
        return;
    }
    macro_rules! run_cmp {
        ($pred:expr) => {{
            let pred = $pred;
            let dst = &mut out.spare_capacity_mut()[..rows];
            match cell {
                None => {
                    for ((slot, &x), &y) in dst.iter_mut().zip(&a[..rows]).zip(&b[..rows]) {
                        slot.write(pred(x, y));
                    }
                }
                Some(CellSide::Left) => {
                    let x = a[0];
                    for (slot, &y) in dst.iter_mut().zip(&b[..rows]) {
                        slot.write(pred(x, y));
                    }
                }
                Some(CellSide::Right) => {
                    let y = b[0];
                    for (slot, &x) in dst.iter_mut().zip(&a[..rows]) {
                        slot.write(pred(x, y));
                    }
                }
            }
        }};
    }
    match op {
        CmpOp::Eq => run_cmp!(|x: T, y: T| x == y),
        CmpOp::Ne => run_cmp!(|x: T, y: T| x != y),
        CmpOp::Lt => run_cmp!(|x: T, y: T| x < y),
        CmpOp::Le => run_cmp!(|x: T, y: T| x <= y),
        CmpOp::Gt => run_cmp!(|x: T, y: T| x > y),
        CmpOp::Ge => run_cmp!(|x: T, y: T| x >= y),
    }
    // SAFETY: every element in `dst[..rows]` was initialized above.
    unsafe { out.set_len(rows) };
}

fn checked_int_slice_binary_funded<T: Numeric>(
    a: &[T],
    b: &[T],
    cell: Option<CellSide>,
    rows: usize,
    op: BinOp,
    valid: &Validity,
    res: &mut MemoryReservation,
) -> Result<Vec<T>> {
    let mut out = try_alloc_exact_vec::<T>(rows, res, "column values")?;
    if rows == 0 {
        return Ok(out);
    }
    let dense = !valid.has_nulls();
    macro_rules! run_checked {
        ($checked:path, $name:literal) => {{
            let ok = {
                let dst = &mut out.spare_capacity_mut()[..rows];
                if dense {
                    match cell {
                        None => dst.iter_mut().zip(&a[..rows]).zip(&b[..rows]).try_for_each(
                            |((slot, &x), &y)| match $checked(x, y) {
                                Some(v) => {
                                    slot.write(v);
                                    Ok(())
                                }
                                None => Err(()),
                            },
                        ),
                        Some(CellSide::Left) => {
                            let x = a[0];
                            dst.iter_mut().zip(&b[..rows]).try_for_each(|(slot, &y)| {
                                match $checked(x, y) {
                                    Some(v) => {
                                        slot.write(v);
                                        Ok(())
                                    }
                                    None => Err(()),
                                }
                            })
                        }
                        Some(CellSide::Right) => {
                            let y = b[0];
                            dst.iter_mut().zip(&a[..rows]).try_for_each(|(slot, &x)| {
                                match $checked(x, y) {
                                    Some(v) => {
                                        slot.write(v);
                                        Ok(())
                                    }
                                    None => Err(()),
                                }
                            })
                        }
                    }
                } else {
                    match cell {
                        None => dst
                            .iter_mut()
                            .zip(&a[..rows])
                            .zip(&b[..rows])
                            .enumerate()
                            .try_for_each(|(i, ((slot, &x), &y))| {
                                if valid.is_valid_in_bounds(i) {
                                    match $checked(x, y) {
                                        Some(v) => {
                                            slot.write(v);
                                            Ok(())
                                        }
                                        None => Err(()),
                                    }
                                } else {
                                    slot.write(T::ZERO);
                                    Ok(())
                                }
                            }),
                        Some(CellSide::Left) => {
                            let x = a[0];
                            dst.iter_mut().zip(&b[..rows]).enumerate().try_for_each(
                                |(i, (slot, &y))| {
                                    if valid.is_valid_in_bounds(i) {
                                        match $checked(x, y) {
                                            Some(v) => {
                                                slot.write(v);
                                                Ok(())
                                            }
                                            None => Err(()),
                                        }
                                    } else {
                                        slot.write(T::ZERO);
                                        Ok(())
                                    }
                                },
                            )
                        }
                        Some(CellSide::Right) => {
                            let y = b[0];
                            dst.iter_mut().zip(&a[..rows]).enumerate().try_for_each(
                                |(i, (slot, &x))| {
                                    if valid.is_valid_in_bounds(i) {
                                        match $checked(x, y) {
                                            Some(v) => {
                                                slot.write(v);
                                                Ok(())
                                            }
                                            None => Err(()),
                                        }
                                    } else {
                                        slot.write(T::ZERO);
                                        Ok(())
                                    }
                                },
                            )
                        }
                    }
                }
            };
            if ok.is_err() {
                drop_and_shrink_vec(out, res);
                return Err(overflow(T::DTYPE, $name));
            }
        }};
    }
    match op {
        BinOp::Add => run_checked!(T::checked_add, "`+`"),
        BinOp::Sub => run_checked!(T::checked_sub, "`-`"),
        BinOp::Mul => run_checked!(T::checked_mul, "`*`"),
    }
    // SAFETY: every element in `out.spare_capacity_mut()[..rows]` was initialized above.
    unsafe { out.set_len(rows) };
    Ok(out)
}

fn checked_int_binary_funded<T: Numeric>(
    rows: usize,
    op: BinOp,
    valid: &Validity,
    res: &mut MemoryReservation,
    pair_at: impl Fn(usize) -> (T, T),
) -> Result<Vec<T>> {
    type CheckedFn<T> = fn(T, T) -> Option<T>;
    let (f, name): (CheckedFn<T>, &str) = match op {
        BinOp::Add => (T::checked_add, "`+`"),
        BinOp::Sub => (T::checked_sub, "`-`"),
        BinOp::Mul => (T::checked_mul, "`*`"),
    };
    let mut out = try_alloc_exact_vec::<T>(rows, res, "column values")?;
    let dense = !valid.has_nulls();
    for i in 0..rows {
        if dense || valid.is_valid_in_bounds(i) {
            let (x, y) = pair_at(i);
            match f(x, y) {
                Some(v) => out.push(v),
                None => {
                    drop_and_shrink_vec(out, res);
                    return Err(overflow(T::DTYPE, name));
                }
            }
        } else {
            out.push(T::ZERO);
        }
    }
    Ok(out)
}

fn check_f64_operand_domain(
    pair: &Pair<'_>,
    column: &Column,
    side: CellSide,
    valid: &Validity,
    op_name: &str,
) -> Result<()> {
    let Some(integers) = column.as_i64() else {
        return Ok(());
    };
    let is_cell = pair.cell == Some(side);
    let dense_all = !valid.has_nulls() && pair.rows > 0;
    let present = |i: usize| {
        if dense_all {
            true
        } else if is_cell {
            valid.null_count() < pair.rows
        } else {
            valid.is_valid_in_bounds(i)
        }
    };
    for (i, &value) in integers.iter().enumerate() {
        if present(i) && !in_f64_domain(value) {
            return Err(outside_f64_domain(value, op_name));
        }
    }
    Ok(())
}

impl Column {
    #[doc(hidden)]
    pub fn arith_funded(
        &self,
        other: Operand<'_>,
        op: ArithOp,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        require_operand_rows(self.len(), other)?;
        let pair = Pair::of(self, other);
        pair.left.require_numeric()?;
        pair.right.require_numeric()?;
        let initial_dtype = arithmetic_dtype(
            pair.left.dtype(),
            pair.right.dtype(),
            op,
            ArithmeticMode::Column { zero_divisor: false },
        )
        .ok_or_else(|| {
            VolasError::DType("arithmetic operator is unsupported for two Boolean operands".into())
        })?;

        // M16(a): refuse when the fixed integer output floor cannot fit BEFORE
        // scanning the divisor column for zero divisors.
        if op == ArithOp::FloorDiv && matches!(initial_dtype, DType::I32 | DType::I64) {
            let elem = if initial_dtype == DType::I32 { 4u128 } else { 8u128 };
            let floor_bytes = (self.len() as u128)
                .checked_mul(elem)
                .ok_or_else(|| capacity_overflow("column values"))?;
            let floor = budget.try_reserve(floor_bytes, "column values")?;
            drop(floor);
        }

        let zero_divisor = op == ArithOp::FloorDiv
            && matches!(initial_dtype, DType::I32 | DType::I64)
            && pair.zero_divisor();
        let dtype = arithmetic_dtype(
            pair.left.dtype(),
            pair.right.dtype(),
            op,
            ArithmeticMode::Column { zero_divisor },
        )
        .ok_or_else(|| {
            VolasError::DType("arithmetic operator is unsupported for two Boolean operands".into())
        })?;

        let mut res = budget.try_reserve(0, "column values")?;
        if matches!(other, Operand::Cell { cell, .. } if !cell.is_valid_in_bounds(0)) {
            return Column::na_of_funded(dtype, self.len(), &mut res);
        }

        let valid = pair_nulls_funded(&pair, &mut res, budget)?;
        let (l, r, rows) = (pair.left, pair.right, pair.rows);
        let masked = valid.has_nulls();

        match (op, dtype, &l.data, &r.data) {
            (ArithOp::Bin(bin), DType::Bool, ColumnValues::Bool(a), ColumnValues::Bool(b)) => {
                let mut out = try_alloc_exact_vec::<bool>(rows, &mut res, "column values")?;
                with_pair_rows!(pair, |li, ri| match bin {
                    BinOp::Add => {
                        for i in 0..rows {
                            out.push(if !masked || valid.is_valid_in_bounds(i) {
                                a[li(i)] || b[ri(i)]
                            } else {
                                false
                            });
                        }
                    }
                    BinOp::Mul => {
                        for i in 0..rows {
                            out.push(if !masked || valid.is_valid_in_bounds(i) {
                                a[li(i)] && b[ri(i)]
                            } else {
                                false
                            });
                        }
                    }
                    BinOp::Sub => unreachable!("Boolean subtraction is rejected before arithmetic"),
                });
                Ok(Column {
                    data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: valid,
                })
            }
            (ArithOp::Bin(bin), DType::I64, ColumnValues::I64(a), ColumnValues::I64(b)) => {
                let out = checked_int_slice_binary_funded::<i64>(
                    a.as_slice(),
                    b.as_slice(),
                    pair.cell,
                    rows,
                    bin,
                    &valid,
                    &mut res,
                )?;
                Ok(Column {
                    data: ColumnValues::I64(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: valid,
                })
            }
            (ArithOp::Bin(bin), DType::I64, _, _) => {
                let out = with_pair_rows!(pair, |li, ri| {
                    checked_int_binary_funded::<i64>(rows, bin, &valid, &mut res, |i| {
                        (l.get_i64(li(i)), r.get_i64(ri(i)))
                    })
                })?;
                Ok(Column {
                    data: ColumnValues::I64(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: valid,
                })
            }
            (ArithOp::Bin(bin), DType::I32, ColumnValues::I32(a), ColumnValues::I32(b)) => {
                let out = checked_int_slice_binary_funded::<i32>(
                    a.as_slice(),
                    b.as_slice(),
                    pair.cell,
                    rows,
                    bin,
                    &valid,
                    &mut res,
                )?;
                Ok(Column {
                    data: ColumnValues::I32(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: valid,
                })
            }
            (ArithOp::Bin(bin), DType::I32, _, _) => {
                let out = with_pair_rows!(pair, |li, ri| {
                    checked_int_binary_funded::<i32>(rows, bin, &valid, &mut res, |i| {
                        (read_i32_operand(l, li(i)), read_i32_operand(r, ri(i)))
                    })
                })?;
                Ok(Column {
                    data: ColumnValues::I32(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: valid,
                })
            }
            (ArithOp::FloorDiv, DType::I64, _, _) => {
                let mut out = try_alloc_exact_vec::<i64>(rows, &mut res, "column values")?;
                let fail = || overflow(DType::I64, "`//`");
                let err = with_pair_rows!(pair, |li, ri| {
                    let mut failure = None;
                    for i in 0..rows {
                        if masked && !valid.is_valid_in_bounds(i) {
                            out.push(0);
                        } else if let Some(q) = ifloordiv(l.get_i64(li(i)), r.get_i64(ri(i))) {
                            out.push(q);
                        } else {
                            failure = Some(fail());
                            break;
                        }
                    }
                    failure
                });
                if let Some(err) = err {
                    drop_and_shrink_vec(out, &mut res);
                    return Err(err);
                }
                Ok(Column {
                    data: ColumnValues::I64(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: valid,
                })
            }
            (ArithOp::FloorDiv, DType::I32, _, _) => {
                let mut out = try_alloc_exact_vec::<i32>(rows, &mut res, "column values")?;
                let fail = || overflow(DType::I32, "`//`");
                let err = with_pair_rows!(pair, |li, ri| {
                    let mut failure = None;
                    for i in 0..rows {
                        if masked && !valid.is_valid_in_bounds(i) {
                            out.push(0);
                        } else if let Some(q) = ifloordiv(l.get_i64(li(i)), r.get_i64(ri(i)))
                            .and_then(|v| i32::try_from(v).ok())
                        {
                            out.push(q);
                        } else {
                            failure = Some(fail());
                            break;
                        }
                    }
                    failure
                });
                if let Some(err) = err {
                    drop_and_shrink_vec(out, &mut res);
                    return Err(err);
                }
                Ok(Column {
                    data: ColumnValues::I32(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: valid,
                })
            }
            (ArithOp::Bin(bin), DType::F32, ColumnValues::F32(a), ColumnValues::F32(b)) => {
                let mut out = try_alloc_exact_vec::<f32>(rows, &mut res, "column values")?;
                let v = masked.then_some(&valid);
                with_float_binop!(bin, apply => {
                    fill_slice_pair(&mut out, a.as_slice(), b.as_slice(), pair.cell, rows, v, apply);
                });
                Column::from_f32_buffer(finish_vec_buffer(out, &mut res, "column values")?, valid)
            }
            (ArithOp::Div, DType::F64, ColumnValues::F32(a), ColumnValues::F32(b)) => {
                let mut out = try_alloc_exact_vec::<f64>(rows, &mut res, "column values")?;
                if rows > 0 {
                    let (a, b) = (a.as_slice(), b.as_slice());
                    let dst = &mut out.spare_capacity_mut()[..rows];
                    match (masked, pair.cell) {
                        (false, None) => {
                            for ((slot, &x), &y) in dst.iter_mut().zip(&a[..rows]).zip(&b[..rows]) {
                                slot.write(f64::from(x) / f64::from(y));
                            }
                        }
                        (false, Some(CellSide::Left)) => {
                            let x = f64::from(a[0]);
                            for (slot, &y) in dst.iter_mut().zip(&b[..rows]) {
                                slot.write(x / f64::from(y));
                            }
                        }
                        (false, Some(CellSide::Right)) => {
                            let y = f64::from(b[0]);
                            for (slot, &x) in dst.iter_mut().zip(&a[..rows]) {
                                slot.write(f64::from(x) / y);
                            }
                        }
                        (true, _) => {
                            with_pair_rows!(pair, |li, ri| {
                                for (i, slot) in dst.iter_mut().enumerate() {
                                    slot.write(if valid.is_valid_in_bounds(i) {
                                        f64::from(a[li(i)]) / f64::from(b[ri(i)])
                                    } else {
                                        0.0
                                    });
                                }
                            });
                        }
                    }
                    // SAFETY: every element in `dst[..rows]` was initialized above.
                    unsafe { out.set_len(rows) };
                }
                Column::from_f64_buffer(finish_vec_buffer(out, &mut res, "column values")?, valid)
            }
            (op, DType::F64, ColumnValues::F64(a), ColumnValues::F64(b)) => {
                let mut out = try_alloc_exact_vec::<f64>(rows, &mut res, "column values")?;
                let (a, b) = (a.as_slice(), b.as_slice());
                let v = masked.then_some(&valid);
                match op {
                    ArithOp::Bin(bin) => with_float_binop!(bin, apply => {
                        fill_slice_pair(&mut out, a, b, pair.cell, rows, v, apply);
                    }),
                    ArithOp::Div => {
                        fill_slice_pair(&mut out, a, b, pair.cell, rows, v, std::ops::Div::div);
                    }
                    ArithOp::FloorDiv => {
                        fill_slice_pair(&mut out, a, b, pair.cell, rows, v, float_floordiv);
                    }
                }
                Column::from_f64_buffer(finish_vec_buffer(out, &mut res, "column values")?, valid)
            }
            (_, DType::F64, _, _) => {
                let mut out = try_alloc_exact_vec::<f64>(rows, &mut res, "column values")?;
                let op_name = op.float_domain_name();
                if let Err(err) = check_f64_operand_domain(&pair, l, CellSide::Left, &valid, op_name)
                    .and_then(|()| check_f64_operand_domain(&pair, r, CellSide::Right, &valid, op_name))
                {
                    drop_and_shrink_vec(out, &mut res);
                    return Err(err);
                }
                with_pair_rows!(pair, |li, ri| match op {
                    ArithOp::Bin(bin) => with_float_binop!(bin, apply => {
                        for i in 0..rows {
                            out.push(if !masked || valid.is_valid_in_bounds(i) {
                                apply(l.get_f64(li(i)), r.get_f64(ri(i)))
                            } else {
                                0.0
                            });
                        }
                    }),
                    ArithOp::Div => {
                        for i in 0..rows {
                            out.push(if !masked || valid.is_valid_in_bounds(i) {
                                l.get_f64(li(i)) / r.get_f64(ri(i))
                            } else {
                                0.0
                            });
                        }
                    }
                    ArithOp::FloorDiv => {
                        for i in 0..rows {
                            out.push(if !masked || valid.is_valid_in_bounds(i) {
                                float_floordiv(l.get_f64(li(i)), r.get_f64(ri(i)))
                            } else {
                                0.0
                            });
                        }
                    }
                });
                Column::from_f64_buffer(finish_vec_buffer(out, &mut res, "column values")?, valid)
            }
            _ => unreachable!("arithmetic output dtype was validated"),
        }
    }

    #[doc(hidden)]
    pub fn compare_funded(
        &self,
        other: Operand<'_>,
        op: CmpOp,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        require_operand_rows(self.len(), other)?;
        let pair = Pair::of(self, other);
        pair.check_comparable()?;
        let mut res = budget.try_reserve(0, "column values")?;
        let mut out = try_alloc_exact_vec::<bool>(pair.rows, &mut res, "column values")?;
        if pair.left.has_missing() || pair.right.has_missing() {
            let validity = match pair_nulls_funded(&pair, &mut res, budget) {
                Ok(v) => v,
                Err(err) => {
                    drop_and_shrink_vec(out, &mut res);
                    return Err(err);
                }
            };
            let mask_missing = pair.left.dtype() == DType::Utf8;
            let mut i = 0usize;
            pair.for_each_order(|order| {
                let value = if mask_missing && !validity.is_valid_in_bounds(i) {
                    false
                } else {
                    op.matches_optional(order)
                };
                out.push(value);
                i += 1;
            });
            return Ok(Column {
                data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
                validity,
            });
        }
        match (&pair.left.data, &pair.right.data) {
            (ColumnValues::F64(a), ColumnValues::F64(b)) => {
                fill_dense_cmp(&mut out, a.as_slice(), b.as_slice(), pair.cell, pair.rows, op);
            }
            (ColumnValues::F32(a), ColumnValues::F32(b)) => {
                fill_dense_cmp(&mut out, a.as_slice(), b.as_slice(), pair.cell, pair.rows, op);
            }
            (ColumnValues::I64(a), ColumnValues::I64(b)) => {
                fill_dense_cmp(&mut out, a.as_slice(), b.as_slice(), pair.cell, pair.rows, op);
            }
            (ColumnValues::I32(a), ColumnValues::I32(b)) => {
                fill_dense_cmp(&mut out, a.as_slice(), b.as_slice(), pair.cell, pair.rows, op);
            }
            (ColumnValues::Datetime(a), ColumnValues::Datetime(b)) => {
                fill_dense_cmp(&mut out, a.as_slice(), b.as_slice(), pair.cell, pair.rows, op);
            }
            (ColumnValues::Bool(a), ColumnValues::Bool(b)) => {
                fill_dense_cmp(&mut out, a.as_slice(), b.as_slice(), pair.cell, pair.rows, op);
            }
            _ => pair.for_each_order(|o| out.push(op.matches_optional(o))),
        }
        Ok(Column {
            data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
            validity: Validity::dense(),
        })
    }

    #[doc(hidden)]
    pub fn logical_funded(
        &self,
        other: Operand<'_>,
        op: BoolOp,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        require_operand_rows(self.len(), other)?;
        let right = match other {
            Operand::Column(column) => Some(column),
            // A missing scalar with the default float dtype is untyped here.
            Operand::Cell { cell, .. } if cell.dtype().is_float() && !cell.is_valid(0) => None,
            Operand::Cell { cell, .. } => Some(cell),
        };
        let pair = BitwisePair::checked(self, right)?;
        let scalar = matches!(other, Operand::Cell { .. });
        let rows = self.len();
        let mut res = budget.try_reserve(0, "column values")?;

        match pair {
            BitwisePair::Bool(l, r) => {
                let needs_val =
                    l.valid.has_nulls() || r.as_ref().is_none_or(|right| right.valid.has_nulls());
                let mut out = try_alloc_exact_vec::<bool>(rows, &mut res, "column values")?;
                let cell = |i: usize| {
                    let j = if scalar { 0 } else { i };
                    kleene(l.cell(i), r.as_ref().and_then(|right| right.cell(j)), op)
                };
                for i in 0..rows {
                    out.push(cell(i).unwrap_or(false));
                }
                let validity = if needs_val {
                    match Validity::try_from_flags_funded((0..rows).map(|i| cell(i).is_some()), &mut res)
                    {
                        Ok(v) => v,
                        Err(err) => {
                            drop_and_shrink_vec(out, &mut res);
                            return Err(err);
                        }
                    }
                } else {
                    Validity::dense()
                };
                Ok(Column {
                    data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
                    validity,
                })
            }
            BitwisePair::I32(l, r) => int_bitwise_funded(
                rows,
                l,
                r,
                scalar,
                |a, b| integer_bitwise(op, a, b),
                |buf, validity| Column { data: ColumnValues::I32(buf), validity },
                &mut res,
                budget,
            ),
            BitwisePair::I64(l, r) => int_bitwise_funded(
                rows,
                l,
                r,
                scalar,
                |a, b| integer_bitwise(op, a, b),
                |buf, validity| Column { data: ColumnValues::I64(buf), validity },
                &mut res,
                budget,
            ),
            BitwisePair::I32I64(l, r) => int_bitwise_funded(
                rows,
                l,
                Some(r),
                scalar,
                |a, b| integer_bitwise(op, a.map(i64::from), b),
                |buf, validity| Column { data: ColumnValues::I64(buf), validity },
                &mut res,
                budget,
            ),
            BitwisePair::I64I32(l, r) => int_bitwise_funded(
                rows,
                l,
                Some(r),
                scalar,
                |a, b| integer_bitwise(op, a, b.map(i64::from)),
                |buf, validity| Column { data: ColumnValues::I64(buf), validity },
                &mut res,
                budget,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn int_bitwise_funded<L: Copy, R: Copy, T: Default + crate::Element>(
    rows: usize,
    left: BitwiseSlice<'_, L>,
    right: Option<BitwiseSlice<'_, R>>,
    scalar: bool,
    apply: impl Fn(Option<L>, Option<R>) -> Option<T>,
    build: fn(crate::Buffer<T>, Validity) -> Column,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> Result<Column> {
    let mut out = try_alloc_exact_vec::<T>(rows, res, "column values")?;
    for i in 0..rows {
        let j = if scalar { 0 } else { i };
        let cell = apply(left.cell(i), right.as_ref().and_then(|r| r.cell(j)));
        out.push(cell.unwrap_or_default());
    }
    let validity = match right.as_ref().map(|r| r.valid) {
        None => Validity::missing_prefix(rows, rows),
        Some(rv) if !left.valid.has_nulls() && !rv.has_nulls() => Validity::dense(),
        Some(rv) if scalar => {
            if rv.is_valid(0) {
                let mut v = left.valid.clone();
                if let Err(err) = v.admit_on(budget, "column values") {
                    drop_and_shrink_vec(out, res);
                    return Err(err);
                }
                v
            } else {
                Validity::missing_prefix(rows, rows)
            }
        }
        Some(rv) if !rv.has_nulls() => {
            let mut v = left.valid.clone();
            if let Err(err) = v.admit_on(budget, "column values") {
                drop_and_shrink_vec(out, res);
                return Err(err);
            }
            v
        }
        Some(rv) if !left.valid.has_nulls() => {
            let mut v = rv.clone();
            if let Err(err) = v.admit_on(budget, "column values") {
                drop_and_shrink_vec(out, res);
                return Err(err);
            }
            v
        }
        Some(rv) => match Validity::try_from_flags_funded(
            (0..rows).map(|i| left.valid.is_valid_in_bounds(i) && rv.is_valid_in_bounds(i)),
            res,
        ) {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(out, res);
                return Err(err);
            }
        },
    };
    Ok(build(finish_vec_buffer(out, res, "column values")?, validity))
}
