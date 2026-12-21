//! Exact integer paths: comparisons, order, reductions and fills
//! never round through float64; float64 math raises for an int64 past 2^53.

use super::*;

const T: i64 = 1 << 53;
const B: i64 = T + 1;

fn bools(c: Column) -> Vec<bool> {
    c.as_bool().unwrap().to_vec()
}

fn precision_err<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(VolasError::PrecisionLoss(_)))
}

#[test]
fn numeric_compare_is_exact() {
    let mut budget = crate::MemoryBudget::tracked();
    let b = Column::i64(vec![B, 1]);
    assert_eq!(bools(b.compare_in_budget(Operand::Column(&Column::i64(vec![T, 1])), CmpOp::Gt, &mut budget).unwrap()), [true, false]);
    assert_eq!(bools(b.compare_in_budget(Operand::Column(&Column::f64(vec![T as f64, f64::NAN])), CmpOp::Ne, &mut budget).unwrap()), [true, true]);
    assert_eq!(bools(Column::f64(vec![T as f64, 0.5]).compare_in_budget(Operand::Column(&b), CmpOp::Lt, &mut budget).unwrap()), [true, true]);
    // a missing int side: only `!=` holds
    let na = Column::i64_masked(vec![0, 1], Validity::from_valid_iter(2, [false, true]).unwrap());
    assert_eq!(bools(na.compare_in_budget(Operand::Column(&Column::f64(vec![0.0, 1.0])), CmpOp::Eq, &mut budget).unwrap()), [false, true]);
    assert_eq!(bools(Column::f64(vec![0.0, 1.0]).compare_in_budget(Operand::Column(&na), CmpOp::Ne, &mut budget).unwrap()), [true, false]);
    assert_eq!(bools(Column::i32(vec![1]).compare_in_budget(Operand::Column(&Column::bool(vec![true])), CmpOp::Eq, &mut budget).unwrap()), [true]);
    assert_eq!(bools(Column::f32(vec![1.5]).compare_in_budget(Operand::Column(&Column::f64(vec![1.5])), CmpOp::Eq, &mut budget).unwrap()), [true]);
}

#[test]
fn monotonic_is_typed() {
    assert!(!Column::i64(vec![B, T]).is_monotonic(true));
    assert!(Column::i64(vec![B, T]).is_monotonic(false));
    assert!(Column::str(vec!["a".into(), "b".into()]).is_monotonic(true));
    assert!(!Column::f64(vec![1.0, f64::NAN]).is_monotonic(true));
    assert!(Column::datetime(vec![3]).unwrap().is_monotonic(false));
}

#[test]
fn from_scalars_takes_the_supertype_losslessly() {
    let mut budget = crate::MemoryBudget::tracked();
    let ints = Column::from_scalars_in_budget(&[(DType::I64, Scalar::I64(B)), (DType::I64, Scalar::NA(DType::I64))], &mut budget).unwrap();
    assert_eq!(ints.as_i64().unwrap()[0], B);
    assert!(!ints.is_valid(1));
    let i32s = Column::from_scalars_in_budget(&[(DType::I32, Scalar::I32(3))], &mut budget).unwrap();
    assert_eq!(i32s, Column::i32(vec![3]));
    let mixed = Column::from_scalars_in_budget(&[(DType::I64, Scalar::I64(1 << 60)), (DType::F32, Scalar::F32(0.5))], &mut budget);
    assert!(mixed.unwrap().equals(&Column::f64(vec![(1u64 << 60) as f64, 0.5])));
    assert!(Column::from_scalars_in_budget(&[(DType::I64, Scalar::I64(B)), (DType::F64, Scalar::F64(0.5))], &mut budget).is_err());
    assert!(Column::from_scalars_in_budget(&[(DType::I64, Scalar::Bool(true))], &mut budget).unwrap().equals(&Column::i64(vec![1])));
    assert_eq!(Column::from_scalars_in_budget(&[], &mut budget).unwrap().dtype(), DType::F64);
    let dtypes = [Scalar::F64(0.0), Scalar::F32(0.0), Scalar::I64(0), Scalar::I32(0), Scalar::Bool(true)]
        .map(|s| s.dtype());
    assert_eq!(dtypes, [DType::F64, DType::F32, DType::I64, DType::I32, DType::Bool]);
}

#[test]
fn float64_math_guard() {
    let big = Column::i64(vec![B, 1]);
    assert!(precision_err(big.to_f64_domain("mean")));
    let hidden = Column::i64_masked(vec![B, 1], Validity::from_valid_iter(2, [false, true]).unwrap());
    assert!(hidden.to_f64_domain("mean").is_ok()); // a missing payload is not a value
    assert_eq!(Column::i64(vec![T, -T]).to_f64_domain("mean").unwrap(), vec![T as f64, -T as f64]);
    let mut budget = crate::MemoryBudget::tracked();
    assert!(precision_err(big.arith_in_budget(Operand::Column(&Column::i64(vec![1, 1])), ArithOp::Div, &mut budget)));
    assert!(precision_err(big.arith_in_budget(Operand::Column(&Column::i64(vec![0, 1])), ArithOp::FloorDiv, &mut budget)));
    assert!(precision_err(big.binary(&Column::f64(vec![0.5, 0.5]), BinOp::Add)));
    assert!(precision_err(big.clip(Some(ClipBound::Float(0.5)), None)));
}

#[test]
fn float_select_converts_only_the_picked_cells() {
    let s = Column::i64(vec![B, 2]);
    // B is replaced, never converted: fine
    let r = select_aligned(&s, &[false, true], &Column::f64(vec![0.5, 0.5])).unwrap();
    assert!(r.equals(&Column::f64(vec![0.5, 2.0])));
    // With no replacement selected the result stays exact I64.
    assert_eq!(select_aligned(&s, &[true, true], &Column::f64(vec![0.5, 0.5])).unwrap(), s);
    // B is kept in a float64 result: inexact, raises.
    assert!(select_aligned(&s, &[true, false], &Column::f64(vec![0.5, 0.5])).is_err());
    let r = select_aligned(&Column::f32(vec![1.5]), &[false], &Column::i64(vec![3])).unwrap();
    assert!(r.equals(&Column::f64(vec![3.0])));
    assert!(matches!(
        select_aligned(&Column::bool(vec![true]), &[true], &Column::f64(vec![0.5])),
        Err(VolasError::DType(_))
    ));
    let st = Column::str(vec!["a".into()]);
    assert!(matches!(select_aligned(&st, &[true], &Column::f64(vec![0.5])), Err(VolasError::DType(_))));
    assert!(matches!(select_aligned(&st, &[false], &Column::f64(vec![0.5])), Err(VolasError::DType(_))));
    // fillna promoting an int column to float is lossless too
    let holes = Column::i64_masked(vec![B, 0], Validity::from_valid_iter(2, [true, false]).unwrap());
    assert!(fill_numeric_cell(&holes, 0.5).is_err());
}

#[test]
fn change_detection_compares_present_bits_and_ignores_missing_payloads() {
    let pairs = [
        (Column::f64(vec![-0.0]), Column::f64(vec![0.0])),
        (Column::f32(vec![-0.0]), Column::f32(vec![0.0])),
    ];
    for (a, b) in pairs {
        assert!(a.equals(&b)); // public value semantics stay unchanged
        assert!(!a.equals_exact(&b) && !b.equals_exact(&a));
        assert!(a.equals_exact(&a));
    }
    let pairs = [
        (Column::f64(vec![f64::NAN, f64::INFINITY, -0.0]),
         Column::f64(vec![f64::from_bits(0x7ff8000000000042), f64::INFINITY, -0.0])),
        (Column::f32(vec![f32::NAN, f32::NEG_INFINITY, 0.0]),
         Column::f32(vec![f32::from_bits(0x7fc00042), f32::NEG_INFINITY, 0.0])),
        (Column::i64_masked(vec![1 << 54, 9], Validity::from_valid_iter(2, [true, false]).unwrap()),
         Column::i64_masked(vec![1 << 54, 0], Validity::from_valid_iter(2, [true, false]).unwrap())),
    ];
    for (a, b) in pairs {
        assert_eq!(a.equals_exact(&b), a.dtype() == DType::I64);
        assert_eq!(b.equals_exact(&a), a.dtype() == DType::I64);
        assert!(!a.equals_exact(&b.slice_in_budget(0, 1, &mut crate::MemoryBudget::tracked()).unwrap()));
    }
    for (a, b) in [
        (Column::f64(vec![f64::NAN]), Column::f64(vec![0.0])),
        (Column::f32(vec![0.0]), Column::f32(vec![f32::NAN])),
        (Column::f64(vec![1.0]), Column::f64(vec![2.0])),
        (Column::f32(vec![1.0]), Column::f32(vec![2.0])),
        (Column::f64(vec![f64::INFINITY]), Column::f64(vec![f64::NEG_INFINITY])),
        (Column::f32(vec![f32::INFINITY]), Column::f32(vec![f32::NEG_INFINITY])),
        (Column::f64(vec![0.0]), Column::f32(vec![0.0])),
        (Column::i64(vec![(1 << 54) + 1]), Column::i64(vec![1 << 54])),
    ] {
        assert!(!a.equals_exact(&b) && !b.equals_exact(&a));
    }
}

fn fill_numeric_cell(source: &Column, value: f64) -> crate::Result<Column> {
    use crate::column::selection::{Keep, Replacement, Selection};
    let cell = Column::f64(vec![value]);
    Selection::new(
        source,
        Keep::ValidOrBeyondLimit { limit: None },
        Replacement::Cell(&cell),
    )?
    .execute(&mut crate::MemoryBudget::tracked())
}
