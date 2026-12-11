//! Typed element operations shared by column evaluation and continuation.

use volas_core::column::{
    ArithOp, BinOp, BoolOp, CastTarget, CmpOp, UnaryOp as ColumnUnaryOp, arith_f64,
    compare_numeric, kleene, neg_numeric,
};
use volas_core::materialization::{AdmittedWorkspace, MemoryBudget};
use volas_core::{Column, ColumnOpPlan, DType, Result, Scalar, VolasError};

use crate::types::{Op, UnaryOp};

#[derive(Clone, Copy)]
pub(crate) enum Value {
    Int(i64),
    Float(f64),
    Bool(Option<bool>),
    NA,
}

impl Value {
    pub(crate) fn truth(self) -> Option<bool> {
        self.scalar().truth()
    }

    pub(crate) fn scalar(self) -> Scalar {
        match self {
            Self::Int(value) => Scalar::I64(value),
            Self::Float(value) => Scalar::F64(value),
            Self::Bool(Some(value)) => Scalar::Bool(value),
            Self::Bool(None) => Scalar::NA(DType::Bool),
            Self::NA => Scalar::NA(DType::F64),
        }
    }

    pub(crate) fn from_scalar(value: Scalar) -> Self {
        match value {
            Scalar::I64(value) => Self::Int(value),
            Scalar::I32(value) => Self::Int(i64::from(value)),
            Scalar::F32(value) => Self::Float(f64::from(value)),
            Scalar::F64(value) => Self::Float(value),
            Scalar::Bool(value) => Self::Bool(Some(value)),
            Scalar::NA(DType::Bool) => Self::Bool(None),
            Scalar::NA(_) => Self::NA,
        }
    }
}

pub(crate) fn unary(op: UnaryOp, value: Value) -> Result<Value> {
    Ok(match op {
        UnaryOp::Not => Value::Bool(value.truth().map(|truth| !truth)),
        UnaryOp::Neg => Value::from_scalar(neg_numeric(value.scalar())?),
    })
}

fn compare(lhs: Value, rhs: Value, op: CmpOp) -> Option<bool> {
    compare_numeric(lhs.scalar(), rhs.scalar(), op).expect("numeric directive operands")
}

pub(crate) fn binary(op: Op, lhs: Value, rhs: Value, previous: Option<(Value, Value)>) -> Result<Value> {
    if let Some(op) = arithmetic_op(op) {
        return arith_f64(lhs.scalar(), rhs.scalar(), op).map(Value::from_scalar);
    }
    let logic = |op| kleene(lhs.truth(), rhs.truth(), op);
    let present = |op| compare(lhs, rhs, op);
    Ok(Value::Bool(match op {
        Op::And => logic(BoolOp::And),
        Op::Or => logic(BoolOp::Or),
        Op::Xor => logic(BoolOp::Xor),
        Op::Lt => present(CmpOp::Lt),
        Op::Le => present(CmpOp::Le),
        Op::Eq => present(CmpOp::Eq),
        Op::Ne => present(CmpOp::Ne),
        Op::Ge => present(CmpOp::Ge),
        Op::Gt => present(CmpOp::Gt),
        Op::Cross | Op::CrossUp | Op::CrossDown => {
            let previous = |op| previous.and_then(|(lhs, rhs)| compare(lhs, rhs, op));
            let up = || kleene(previous(CmpOp::Le), present(CmpOp::Gt), BoolOp::And);
            let down = || kleene(previous(CmpOp::Ge), present(CmpOp::Lt), BoolOp::And);
            match op {
                Op::CrossUp => up(),
                Op::CrossDown => down(),
                _ => kleene(up(), down(), BoolOp::Or),
            }
        }
        _ => unreachable!("comparison or logical operator"),
    }))
}

pub(crate) fn at(column: &Column, row: usize) -> Option<Value> {
    column.numeric_scalar_at(row).ok().map(Value::from_scalar)
}

fn collect_fixed<T: Copy>(
    rows: usize, dtype: DType, nullable: bool, default: T, workspace: Option<AdmittedWorkspace>,
    values: impl Iterator<Item = Result<Option<T>>>,
    column: impl FnOnce(Vec<T>, volas_core::Validity) -> Result<Column>,
) -> Result<Column> {
    let plan = ColumnOpPlan::for_fixed_output(dtype, rows, nullable, "directive column operation");
    let mut host_budget = MemoryBudget::host_default();
    let mut host_scope = host_budget.scope();
    let mut admitted = match workspace {
        Some(workspace) => plan.admit_in_workspace(workspace, 0)?,
        None => plan.admit(&mut host_scope)?,
    };
    let slot = admitted.slot(0);
    let mut out = admitted.plan_mut().alloc_vec(slot, rows)?;
    let validity = if nullable {
        let mut mask = admitted.plan_mut().alloc_validity_builder(slot, rows)?;
        for value in values {
            let value = value?;
            out.push(value.unwrap_or(default));
            mask.extend(std::iter::once(value.is_some()));
        }
        mask.finish()
    } else {
        for value in values { out.push(value?.unwrap_or(default)); }
        volas_core::Validity::dense()
    };
    admitted.finish();
    host_scope.commit();
    column(out, validity)
}

fn cmp_op(op: Op) -> Option<CmpOp> {
    Some(match op {
        Op::Lt => CmpOp::Lt,
        Op::Le => CmpOp::Le,
        Op::Eq => CmpOp::Eq,
        Op::Ne => CmpOp::Ne,
        Op::Ge => CmpOp::Ge,
        Op::Gt => CmpOp::Gt,
        _ => return None,
    })
}

fn arithmetic_op(op: Op) -> Option<ArithOp> {
    Some(match op {
        Op::Add => ArithOp::Bin(BinOp::Add),
        Op::Sub => ArithOp::Bin(BinOp::Sub),
        Op::Mul => ArithOp::Bin(BinOp::Mul),
        Op::Div => ArithOp::Div,
        _ => return None,
    })
}

fn budget(workspace: Option<&AdmittedWorkspace>) -> MemoryBudget {
    match workspace {
        Some(workspace) => MemoryBudget::with_cap(Some(workspace.remaining_bytes().unwrap_or(0))),
        None => MemoryBudget::host_default(),
    }
}

pub(crate) fn unary_column(op: UnaryOp, c: &Column, origin: usize, workspace: Option<AdmittedWorkspace>) -> Result<Column> {
    if op == UnaryOp::Neg {
        let dtype = if c.dtype().is_float() { DType::F64 } else { DType::I64 };
        let mut budget = budget(workspace.as_ref());
        let promoted = c.astype_in_budget(CastTarget::DType(dtype), &mut budget)?;
        return promoted.unary_in_budget(ColumnUnaryOp::Neg, &mut budget).map_err(|error| {
            if matches!(error, VolasError::Overflow(_)) {
                if let Some(row) = (0..promoted.len()).find(|&row| {
                    promoted.numeric_scalar_at(row).and_then(neg_numeric).is_err()
                }) {
                    return volas_compute::resume::input_error_at_row(error, origin + row);
                }
            }
            error
        });
    }
    let values = (0..c.len()).map(|i| Ok(c.truth_at(i).map(|truth| !truth)));
    collect_fixed(c.len(), DType::Bool, c.null_count() != 0, false, workspace, values, Column::bool_with)
}

pub(crate) fn binary_column(op: Op, l: &Column, r: &Column, origin: usize, workspace: Option<AdmittedWorkspace>) -> Result<Column> {
    if l.len() != r.len() {
        return Err(VolasError::Shape("directive operands have different lengths".into()));
    }
    if let Some(op) = cmp_op(op) {
        return l.compare_in_budget(r.into(), op, &mut budget(workspace.as_ref()));
    }
    if let Some(op) = arithmetic_op(op) {
        if l.dtype() == DType::F64 && r.dtype() == DType::F64 {
            return l.arith_in_budget(r.into(), op, &mut budget(workspace.as_ref()));
        }
        // Match the hot step's pairwise precision gate and f64 result dtype.
        let apply = |row| arith_f64(l.numeric_scalar_at(row)?, r.numeric_scalar_at(row)?, op)
            .map_err(|error| volas_compute::resume::input_error_at_row(error, origin + row));
        if l.dtype() == DType::I64 || r.dtype() == DType::I64 {
            let outside = |column: &Column, row| {
                column.as_i64().is_some_and(|values| !volas_core::numeric::in_f64_domain(values[row]))
            };
            if let Some(row) = (0..l.len()).find(|&row| {
                l.is_valid(row) && r.is_valid(row) && (outside(l, row) || outside(r, row))
            }) {
                apply(row)?;
            }
        }
        let values = (0..l.len()).map(|row| {
            match apply(row)? {
                Scalar::F64(value) => Ok(Some(value)),
                Scalar::NA(DType::F64) => Ok(None),
                _ => unreachable!("directive arithmetic returns float64"),
            }
        });
        let nullable = l.null_count() != 0 || r.null_count() != 0;
        return collect_fixed(l.len(), DType::F64, nullable, 0.0, workspace, values, Column::f64_with);
    }

    let crossing = matches!(op, Op::Cross | Op::CrossUp | Op::CrossDown);
    let values = (0..l.len()).map(|i| {
        let a = at(l, i).expect("numeric operand");
        let b = at(r, i).expect("numeric operand");
        let previous = if crossing { i.checked_sub(1).and_then(|p| Some((at(l, p)?, at(r, p)?))) } else { None };
        binary(op, a, b, previous).map(Value::truth)
    });
    collect_fixed(l.len(), DType::Bool, true, false, workspace, values, Column::bool_with)
}

#[cfg(test)]
mod traversal_tests {
    use super::*;

    #[test]
    fn ieee_nan_and_infinity_remain_valid() {
        let nan = Value::Float(f64::NAN);
        let infinity = Value::Float(f64::INFINITY);
        assert_eq!(nan.truth(), Some(true));
        assert_eq!(infinity.truth(), Some(true));
        assert_eq!(binary(Op::Eq, nan, nan, None).unwrap().truth(), Some(false));
        assert_eq!(binary(Op::Ne, nan, nan, None).unwrap().truth(), Some(true));
        assert_eq!(binary(Op::Ne, nan, Value::NA, None).unwrap().truth(), None);
        assert_eq!(binary(Op::Eq, infinity, infinity, None).unwrap().truth(), Some(true));
    }

    #[test]
    fn directive_comparisons_match_core_for_all_numeric_pairs_and_slices() {
        let columns = [
            Column::f64_with(vec![1.0, f64::NAN, 0.0], volas_core::Validity::from_valid_iter(3, [true, true, false]).unwrap()).unwrap(),
            Column::f32(vec![1.0, f32::NAN, -1.0]),
            Column::i64_from_options(vec![Some(9_007_199_254_740_993), None, Some(i64::MIN)]),
            Column::i32(vec![1, 0, -1]),
            Column::bool_from_options(vec![Some(true), None, Some(false)]),
        ];
        let comparisons = [(Op::Lt, CmpOp::Lt), (Op::Le, CmpOp::Le), (Op::Eq, CmpOp::Eq),
            (Op::Ne, CmpOp::Ne), (Op::Ge, CmpOp::Ge), (Op::Gt, CmpOp::Gt)];
        for left in &columns {
            for right in &columns {
                for (op, cmp) in comparisons {
                    for (start, end) in [(0, 0), (0, 3), (1, 3)] {
                        let l = left.slice(start, end).unwrap();
                        let r = right.slice(start, end).unwrap();
                        let expected = l.compare(&r, cmp).unwrap();
                        let actual = binary_column(op, &l, &r, 0, None).unwrap();
                        assert_eq!(actual.as_bool(), expected.as_bool(), "{op:?}, range {start}..{end}");
                        assert_eq!(actual.validity(), expected.validity());
                    }
                }
            }
        }
    }

    #[test]
    fn crossings_keep_the_prior_row_and_exact_integer_boundary() {
        let l = Column::i64(vec![0, 9_007_199_254_740_993, 0]);
        let r = Column::f64(vec![9_007_199_254_740_992.0; 3]);
        for (op, middle, last) in [(Op::Cross, true, true), (Op::CrossUp, true, false), (Op::CrossDown, false, true)] {
            let result = binary_column(op, &l, &r, 0, None).unwrap();
            assert_eq!(result.is_valid(0), op == Op::CrossUp);
            if op == Op::CrossUp { assert_eq!(result.get_f64(0), 0.0); }
            assert_eq!(result.get_f64(1), f64::from(u8::from(middle)));
            assert_eq!(result.get_f64(2), f64::from(u8::from(last)));
            let slice = binary_column(op, &l.slice(1, 3).unwrap(), &r.slice(1, 3).unwrap(), 0, None).unwrap();
            // A slice starts a new traversal and must not read outside its boundary.
            if op != Op::CrossDown { assert!(!slice.is_valid(0)); }
        }
        let missing = Column::f64(vec![f64::NAN; 3]);
        for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
            assert!(binary_column(op, &l, &missing, 0, None).is_err());
        }
    }
}
