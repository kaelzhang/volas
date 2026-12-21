//! Column NA / validity-behaviour tests (missing-value propagation across
//! reductions, cumulatives, elementwise ops, casts, fill, and scatter).

use super::*;

// --- NA (validity) behaviour ---------------------------------------------

fn na_i64(vals: &[i64], present: &[bool]) -> Column {
    Column::i64_masked(
        vals.to_vec(),
        Validity::from_valid_iter(present.len(), present.iter().copied()).unwrap(),
    )
}

/// Assert a column's present/missing pattern and present values (NA -> NaN).
fn assert_na(c: &Column, expected: &[f64]) {
    let got = c.to_f64_vec().unwrap();
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected) {
        if e.is_nan() {
            assert!(g.is_nan(), "expected NA, got {g}");
        } else {
            assert_eq!(g, e);
        }
    }
}

#[test]
fn na_is_valid_and_null_count() {
    let c = na_i64(&[1, 0, 3], &[true, false, true]);
    assert!(c.is_valid(0) && !c.is_valid(1) && c.is_valid(2));
    assert_eq!(c.null_count(), 1);
    // float -> NaN, datetime -> NaT (i64::MIN), str -> never missing
    let f = nullable_f64([Some(1.0), Some(f64::NAN), None]);
    assert!(f.is_valid(1) && f.get_f64(1).is_nan() && !f.is_valid(2) && f.null_count() == 1);
    let f32c = nullable_f32([Some(1.0), Some(f32::NAN), None]);
    assert!(f32c.is_valid(1) && f32c.get_f64(1).is_nan() && !f32c.is_valid(2) && f32c.null_count() == 1);
    let d = { let values = vec![i64::MIN, 5]; let valid = crate::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() };
    assert!(!d.is_valid(0) && d.is_valid(1) && d.null_count() == 1);
    let s = Column::str(vec!["a".into()]);
    assert!(s.is_valid(0) && s.null_count() == 0);
    // to_f64_vec maps NA -> NaN
    assert_na(&c, &[1.0, f64::NAN, 3.0]);
}

#[test]
fn na_reductions_skip_missing() {
    let c = na_i64(&[1, 0, 3], &[true, false, true]); // 1, NA, 3
    assert_eq!(c.reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::I64(4));
    assert_eq!(c.reduce(crate::Reduction::Prod, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::I64(3));
    assert_eq!(c.reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::I64(1));
    assert_eq!(c.reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::I64(3));
    // all-NA int -> NaN
    assert!(matches!(na_i64(&[0, 0], &[false, false]).reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::NA(DType::I64)));
    // i32 / bool skip NA, promote to i64
    let i = Column::i32_masked(
        vec![5, 0, 7],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    assert_eq!(i.reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::I64(12));
    assert_eq!(i.reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::I32(5));
    let b = Column::bool_masked(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    assert_eq!(b.reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::I64(1)); // present trues: pos0
    assert_eq!(b.reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::Bool(true)); // any present
    assert_eq!(b.reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::Bool(false)); // all present (true && false)
    assert!(matches!(
        Column::bool_masked(vec![false], Validity::from_valid_iter(1, [false]).unwrap()).reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(),
        Scalar::NA(DType::Bool)
    ));
    // the f64-funnel (mean / std / …) skips NA because to_f64_vec maps it to
    // NaN: here the present values are 1 and 3.
    let present: Vec<f64> = c.to_f64_vec().unwrap().into_iter().filter(|x| !x.is_nan()).collect();
    assert_eq!(present, vec![1.0, 3.0]);
}

#[test]
fn na_cumulatives_propagate() {
    assert_na(
        &na_i64(&[1, 0, 3], &[true, false, true]).cumsum().unwrap(),
        &[1.0, f64::NAN, 4.0],
    );
    assert_na(
        &na_i64(&[2, 0, 3], &[true, false, true]).cumprod().unwrap(),
        &[2.0, f64::NAN, 6.0],
    );
    assert_na(
        &na_i64(&[3, 0, 1], &[true, false, true]).cummax().unwrap(),
        &[3.0, f64::NAN, 3.0],
    );
    assert_na(
        &na_i64(&[3, 0, 1], &[true, false, true]).cummin().unwrap(),
        &[3.0, f64::NAN, 1.0],
    );
    // i32
    let i = Column::i32_masked(
        vec![1, 0, 3],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    assert_na(&i.cumsum().unwrap(), &[1.0, f64::NAN, 4.0]);
    assert_na(&i.cummax().unwrap(), &[1.0, f64::NAN, 3.0]);
    assert_na(&i.cummin().unwrap(), &[1.0, f64::NAN, 1.0]);
    assert_na(&i.cumprod().unwrap(), &[1.0, f64::NAN, 3.0]);
    // bool: cumsum/cumprod -> i64; cummax = running OR, cummin = running AND
    let b = Column::bool_masked(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    assert_eq!(b.cumsum().unwrap().dtype(), DType::I64);
    assert_na(&b.cumsum().unwrap(), &[1.0, f64::NAN, 1.0]);
    assert_na(&b.cumprod().unwrap(), &[1.0, f64::NAN, 0.0]);
    assert_na(&b.cummax().unwrap(), &[1.0, f64::NAN, 1.0]);
    assert_na(&b.cummin().unwrap(), &[1.0, f64::NAN, 0.0]);
}

#[test]
fn na_elementwise_propagate() {
    assert_na(
        &na_i64(&[-1, 0, -3], &[true, false, true]).abs().unwrap(),
        &[1.0, f64::NAN, 3.0],
    );
    assert_na(
        &na_i64(&[12, 0, 28], &[true, false, true])
            .round(-1)
            .unwrap(),
        &[10.0, f64::NAN, 30.0],
    );
    assert_na(
        &na_i64(&[1, 0, 9], &[true, false, true])
            .clip(Some(ClipBound::Float(2.0)), Some(ClipBound::Float(8.0)))
            .unwrap(),
        &[2.0, f64::NAN, 8.0],
    );
    // a non-integral bound promotes int -> float; NA stays NA (NaN)
    let promoted = na_i64(&[1, 0, 9], &[true, false, true])
        .clip(Some(ClipBound::Float(2.5)), None)
        .unwrap();
    assert_eq!(promoted.dtype(), DType::F64);
    assert_na(&promoted, &[2.5, f64::NAN, 9.0]);
    // i32 round keeps i32 + validity
    let r = Column::i32_masked(
        vec![28, 0, 12],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    )
    .round(-1)
    .unwrap();
    assert_eq!(r.dtype(), DType::I32);
    assert_na(&r, &[30.0, f64::NAN, 10.0]);
}

#[test]
fn na_binary_and_select_propagate() {
    // x ∘ NA = NA: combined validity (present only where both present)
    let a = na_i64(&[1, 0, 3], &[true, false, true]);
    let b = na_i64(&[10, 20, 0], &[true, true, false]);
    assert_na(
        &a.binary(&b, BinOp::Add).unwrap(),
        &[11.0, f64::NAN, f64::NAN],
    );
    // bool ∘ bool keeps bool, combined validity
    let bt = Column::bool_masked(
        vec![true, false, true],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    let bf = Column::bool_masked(
        vec![false, true, true],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    );
    assert_na(
        &bt.binary(&bf, BinOp::Add).unwrap(),
        &[1.0, f64::NAN, f64::NAN],
    ); // OR
       // bool ∘ int promotes to int (validity()'s Bool arm)
    assert_na(
        &bt.binary(&Column::i64(vec![1, 1, 1]), BinOp::Add).unwrap(),
        &[2.0, f64::NAN, 2.0],
    );
    // division funnels through f64 (NA -> NaN automatically)
    assert_na(
        &a.arith_in_budget(Operand::Column(&Column::f64(vec![2.0, 2.0, 2.0])), ArithOp::Div, &mut crate::MemoryBudget::tracked()).unwrap(),
        &[0.5, f64::NAN, 1.5],
    );
    // select carries the chosen side's validity
    let other = na_i64(&[9, 9, 9], &[true, true, true]);
    let r = select_aligned(&a, &[true, true, false], &other).unwrap();
    assert_na(&r, &[1.0, f64::NAN, 9.0]);
    // bool select target carries validity too
    let rb = select_aligned(&bt, &[true, true, false], &Column::bool(vec![false, false, false]))
        .unwrap();
    assert_eq!(rb.dtype(), DType::Bool);
    assert_na(&rb, &[1.0, f64::NAN, 0.0]);
    // An aligned float replacement promotes the integer source and preserves valid NaN.
    let i32c = Column::i32(vec![1, 2, 3]);
    let r32 = select_aligned(&i32c, &[true, false, false], &Column::f64(vec![9.0, f64::NAN, 9.0]))
        .unwrap();
    assert_eq!(r32.dtype(), DType::F64);
    assert!((0..3).all(|i| r32.is_valid(i)));
    assert_eq!(r32.get_f64(0), 1.0);
    assert!(r32.get_f64(1).is_nan());
    assert_eq!(r32.get_f64(2), 9.0);
}

#[test]
fn na_shift_and_diff() {
    // float gap = NaN
    assert_na(
        &Column::f64(vec![1.0, 2.0, 3.0]).shift(1).unwrap(),
        &[f64::NAN, 1.0, 2.0],
    );
    assert_na(
        &Column::f32(vec![1.0, 2.0, 3.0]).shift(1).unwrap(),
        &[f64::NAN, 1.0, 2.0],
    );
    // int / bool keep their dtype with an NA gap (PDEP-16 alignment)
    let i = Column::i64(vec![1, 2, 3]);
    assert_eq!(i.shift(1).unwrap().dtype(), DType::I64);
    assert_na(&i.shift(1).unwrap(), &[f64::NAN, 1.0, 2.0]);
    assert_na(&i.shift(-1).unwrap(), &[2.0, 3.0, f64::NAN]);
    assert_na(&Column::i32(vec![1, 2, 3]).shift(1).unwrap(), &[f64::NAN, 1.0, 2.0]);
    let b = Column::bool(vec![true, false, true]);
    assert_eq!(b.shift(1).unwrap().dtype(), DType::Bool);
    assert_na(&b.shift(1).unwrap(), &[f64::NAN, 1.0, 0.0]);
    // datetime gap = NaT; str degrades to an all-missing float column
    assert_na(
        &Column::datetime(vec![10, 20, 30]).unwrap().shift(1).unwrap(),
        &[f64::NAN, 10.0, 20.0],
    );
    assert_na(
        &Column::str(vec!["a".into(), "b".into()]).shift(1).unwrap(),
        &[f64::NAN, f64::NAN],
    );
    // shift carries a pre-existing NA; shift(0) is identity; beyond len -> all NA
    assert_na(
        &na_i64(&[1, 0, 3], &[true, false, true]).shift(1).unwrap(),
        &[f64::NAN, 1.0, f64::NAN],
    );
    assert_na(&i.shift(0).unwrap(), &[1.0, 2.0, 3.0]);
    assert_na(&i.shift(5).unwrap(), &[f64::NAN, f64::NAN, f64::NAN]);

    // diff is subtraction: int keeps int + NA gap, float stays float.
    assert_eq!(
        Column::i64(vec![1, 3, 6]).diff(1).unwrap().dtype(),
        DType::I64
    );
    assert_na(
        &Column::i64(vec![1, 3, 6]).diff(1).unwrap(),
        &[f64::NAN, 2.0, 3.0],
    );
    assert_na(
        &Column::f64(vec![1.0, 3.0, 6.0]).diff(1).unwrap(),
        &[f64::NAN, 2.0, 3.0],
    );
    assert_na(
        &Column::f32(vec![1.0, 3.0, 6.0]).diff(1).unwrap(),
        &[f64::NAN, 2.0, 3.0],
    );
    // negative-n diff (the backward branch of diff_kernel)
    assert_na(
        &Column::f64(vec![1.0, 3.0, 6.0]).diff(-1).unwrap(),
        &[-2.0, -3.0, f64::NAN],
    );
    // bool / str / datetime diff raises (bool-bool subtraction unsupported;
    // str/datetime not numeric / a datetime difference is a timedelta, not f64).
    assert_eq!(Column::bool(vec![true, false, true]).diff(1).unwrap(), Column::bool_from_options([None, Some(true), Some(true)]));
    assert!(Column::str(vec!["a".into(), "b".into()]).diff(1).is_err());
    assert!(Column::datetime(vec![10, 25, 30]).unwrap().diff(1).is_err());
}

#[test]
fn na_take_slice_append_preserve_validity() {
    let mut budget = crate::MemoryBudget::tracked();
    let c = na_i64(&[1, 0, 3, 0, 5], &[true, false, true, false, true]); // 1,NA,3,NA,5
    assert_na(&c.slice_in_budget(1, 4, &mut budget).unwrap(), &[f64::NAN, 3.0, f64::NAN]);
    assert_na(&c.take(&[4, 1, 0]).unwrap(), &[5.0, f64::NAN, 1.0]);
    // dense slice / take stay dense (the validity fast path)
    assert_eq!(Column::i64(vec![1, 2, 3]).slice_in_budget(0, 2, &mut budget).unwrap().null_count(), 0);
    assert_eq!(Column::i64(vec![1, 2, 3]).take(&[2, 0]).unwrap().null_count(), 0);
    // append concatenates validity (NA ++ NA)
    let mut a = na_i64(&[1, 0], &[true, false]);
    a.append_in_budget(&na_i64(&[0, 4], &[false, true]), &mut budget).unwrap();
    assert_na(&a, &[1.0, f64::NAN, f64::NAN, 4.0]);
    // dense ++ dense stays dense
    let mut d = Column::i64(vec![1, 2]);
    d.append_in_budget(&Column::i64(vec![3]), &mut budget).unwrap();
    assert_eq!(d.null_count(), 0);
    // append_na grows bool placeholder rows MISSING (never a present `false`),
    // from a dense mask and from one that already has holes
    let mut b = Column::bool(vec![true, false]);
    b.append_na(2);
    assert_eq!(b.null_count(), 2);
    assert_na(&b, &[1.0, 0.0, f64::NAN, f64::NAN]);
    b.append_na(65); // crosses a bitmap word
    assert_eq!((b.len(), b.null_count()), (69, 67));
    b.check_layout().unwrap();
    b.append_na(0);
    assert_eq!(b.len(), 69);
}

fn fill_missing_cells(source: &Column, replacement: &Column) -> crate::Result<Column> {
    use super::selection::{Keep, Replacement, Selection};
    Selection::new(source, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(replacement))?
        .execute(&mut crate::MemoryBudget::tracked())
}

#[test]
fn a_typed_fill_preserves_or_promotes_numeric_dtype_and_requires_boolean_values() {
    let c = na_i64(&[1, 0, 3], &[true, false, true]);
    let int = fill_missing_cells(&c, &Column::i64(vec![9])).unwrap();
    assert_eq!(int.dtype(), DType::I64);
    assert_na(&int, &[1.0, 9.0, 3.0]);
    let fractional = fill_missing_cells(&c, &Column::f64(vec![2.5])).unwrap();
    assert_eq!(fractional.dtype(), DType::F64);
    assert_na(&fractional, &[1.0, 2.5, 3.0]);

    let mask = || Validity::from_valid_iter(3, [true, false, true]).unwrap();
    let i32c = Column::i32_masked(vec![1, 0, 3], mask());
    let int = fill_missing_cells(&i32c, &Column::i32(vec![9])).unwrap();
    assert_eq!(int.dtype(), DType::I32);
    assert_na(&int, &[1.0, 9.0, 3.0]);
    assert_eq!(fill_missing_cells(&i32c, &Column::f64(vec![2.5])).unwrap().dtype(), DType::F64);

    for (source, dtype) in [(&c, DType::I64), (&i32c, DType::I32)] {
        let integral = fill_missing_cells(source, &Column::f64(vec![9.0])).unwrap();
        assert_eq!(integral.dtype(), dtype);
        assert_na(&integral, &[1.0, 9.0, 3.0]);
    }

    let bc = Column::bool_masked(vec![true, false, false], mask());
    let filled = fill_missing_cells(&bc, &Column::bool(vec![true])).unwrap();
    assert_eq!(filled.dtype(), DType::Bool);
    assert_na(&filled, &[1.0, 1.0, 0.0]);
    for value in [1.0, 5.0] {
        assert!(matches!(fill_missing_cells(&bc, &Column::f64(vec![value])), Err(VolasError::DType(_))));
    }

    assert_na(&fill_missing_cells(
        &nullable_f64([Some(1.), None]), &Column::f64(vec![0.0]),
    ).unwrap(), &[1.0, 0.0]);
    assert_na(&fill_missing_cells(
        &nullable_f32([Some(1.), None]), &Column::f32(vec![0.0]),
    ).unwrap(), &[1.0, 0.0]);
    let dense = Column::i64(vec![1, 2]);
    assert_eq!(fill_missing_cells(&dense, &Column::i64(vec![9])).unwrap(), dense);

    let short_mask = || Validity::from_valid_iter(2, [false, true]).unwrap();
    let datetime = Column::datetime_with(vec![i64::MIN, 20], short_mask()).unwrap();
    let strings = Column::str_masked(vec![String::new(), "a".into()], short_mask());
    for source in [datetime, strings] {
        assert!(matches!(fill_missing_cells(&source, &Column::f64(vec![9.0])), Err(VolasError::DType(_))));
    }
}

#[test]
fn scatter_preserves_validity() {
    // a scatter keeps every other row's NA (regression: a scalar write used to
    // return a dense column and silently turn pre-existing NA into 0 / false)
    let c = na_i64(&[1, 0, 3], &[true, false, true]); // 1, NA, 3
    let r = c.scattered(&[0], &Column::f64(vec![9.0])).unwrap();
    assert_eq!(r.dtype(), DType::I64);
    assert!(r.is_valid(0) && !r.is_valid(1) && r.is_valid(2)); // 9, NA, 3
                                                               // writing NaN marks the position NA and keeps int (no f64 upcast)
    let r2 = c.scattered(&[2], &nullable_f64([None])).unwrap();
    assert_eq!(r2.dtype(), DType::I64);
    assert!(r2.is_valid(0) && !r2.is_valid(1) && !r2.is_valid(2));
    // bool keeps its validity too
    let b = Column::bool_masked(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    let rb = b.scattered(&[0], &Column::bool(vec![false])).unwrap();
    assert!(rb.dtype() == DType::Bool && rb.is_valid(0) && !rb.is_valid(1) && rb.is_valid(2));
    // a present write introduces no NA (null_count stays 0)
    assert_eq!(
        Column::i64(vec![1, 2, 3])
            .scattered(&[0], &Column::f64(vec![9.0]))
            .unwrap()
            .null_count(),
        0
    );
    // a bool source into an int column converts (pandas), keeping validity
    let rib = c.scattered(&[1], &Column::bool(vec![true])).unwrap();
    assert!(rib.dtype() == DType::I64 && rib.is_valid(1));
    // a typed-NA source (what the binding builds for None / NaN into bool) marks
    // the cell NA, keeping bool
    let bn = Column::bool(vec![true, false])
        .scattered(&[0], &Column::na_of_in_budget(DType::Bool, 1, &mut crate::MemoryBudget::tracked()).unwrap())
        .unwrap();
    assert!(bn.dtype() == DType::Bool && !bn.is_valid(0) && bn.is_valid(1));
}

#[test]
fn write_rows_copies_a_shared_full_bitmap_word() {
    // The 65th cell puts the first 64 validity bits in shared storage.
    let present = std::array::from_fn::<_, 65, _>(|row| row != 0);
    let snapshot = na_i64(&[7; 65], &present);
    let mut column = snapshot.clone();
    column.write_rows(0, &Column::i64(vec![9]), &mut crate::MemoryBudget::tracked()).unwrap();

    let mut expected = [7.0; 65];
    expected[0] = 9.0;
    assert_na(&column, &expected);
    expected[0] = f64::NAN;
    assert_na(&snapshot, &expected);
}

#[test]
fn na_of_and_select_edge_arms() {
    // `na_of` (the where/mask default `other`) for the remaining dtypes
    let mut budget = crate::MemoryBudget::tracked();
    assert_eq!(Column::na_of_in_budget(DType::F32, 2, &mut budget).unwrap().dtype(), DType::F32);
    let i32na = Column::na_of_in_budget(DType::I32, 2, &mut budget).unwrap();
    assert!(i32na.dtype() == DType::I32 && !i32na.is_valid(0) && !i32na.is_valid(1));
    let bna = Column::na_of_in_budget(DType::Bool, 2, &mut budget).unwrap();
    assert!(bna.dtype() == DType::Bool && !bna.is_valid(0));
    // `select` errors when the str / datetime arm gets a mismatched `other`
    let cond = vec![true, false];
    assert!(select_aligned(&Column::str(vec!["a".into(), "b".into()]), &cond, &Column::i64(vec![0, 0]))
        .is_err());
    assert!(select_aligned(&Column::datetime(vec![1, 2]).unwrap(), &cond, &Column::i64(vec![0, 0]))
        .is_err());
}

#[test]
fn na_fill_dir() {
    let c = na_i64(&[0, 2, 0, 0, 5], &[false, true, false, false, true]); // NA,2,NA,NA,5
    assert_na(&c.fill_dir(true).unwrap(), &[f64::NAN, 2.0, 2.0, 2.0, 5.0]); // ffill: leading NA stays
    assert_na(&c.fill_dir(false).unwrap(), &[2.0, 2.0, 5.0, 5.0, 5.0]); // bfill: trailing filled
    let i32c = Column::i32_masked(
        vec![7, 0, 0],
        Validity::from_valid_iter(3, [true, false, false]).unwrap(),
    );
    assert_na(&i32c.fill_dir(true).unwrap(), &[7.0, 7.0, 7.0]);
    let bc = Column::bool_masked(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, false, false]).unwrap(),
    );
    assert_na(&bc.fill_dir(true).unwrap(), &[1.0, 1.0, 1.0]);
    assert_na(
        &nullable_f64([Some(1.), None, Some(3.)]).fill_dir(true).unwrap(),
        &[1.0, 1.0, 3.0],
    );
    assert_na(
        &nullable_f32([Some(1.), None]).fill_dir(true).unwrap(),
        &[1.0, 1.0],
    );
    assert_na(
        &{ let values = vec![i64::MIN, 20]; let valid = crate::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }.fill_dir(false).unwrap(),
        &[20.0, 20.0],
    );
    assert_eq!(
        Column::i64(vec![1, 2]).fill_dir(true).unwrap(),
        Column::i64(vec![1, 2])
    ); // dense clone
    assert_eq!(
        Column::str(vec!["a".into()]).fill_dir(true).unwrap(),
        Column::str(vec!["a".into()])
    );
    // str + NA carries values directionally like every other dtype (regression:
    // the Str arm used to `unreachable!()` and panic on a missing cell).
    let sc = Column::str_masked(
        vec!["x".into(), String::new(), String::new(), "z".into()],
        Validity::from_valid_iter(4, [true, false, false, true]).unwrap(),
    ); // "x", NA, NA, "z"
    assert_eq!(
        sc.fill_dir(true).unwrap(), // ffill -> x, x, x, z (no holes left -> dense)
        Column::str(vec!["x".into(), "x".into(), "x".into(), "z".into()])
    );
    assert_eq!(
        sc.fill_dir(false).unwrap(), // bfill -> x, z, z, z
        Column::str(vec!["x".into(), "z".into(), "z".into(), "z".into()])
    );
    // a leading gap stays NA on ffill (nothing to carry in)
    let ff = Column::str_masked(
        vec![String::new(), "a".into()],
        Validity::from_valid_iter(2, [false, true]).unwrap(),
    )
    .fill_dir(true)
    .unwrap();
    assert!(!ff.is_valid(0) && ff.is_valid(1)); // NA, "a"
                                                // a fully-missing str column ffills to itself (all still NA)
    let allna = Column::str_masked(
        vec![String::new(), String::new()],
        Validity::from_valid_iter(2, [false, false]).unwrap(),
    );
    assert_eq!(allna.fill_dir(true).unwrap().null_count(), 2);
}

#[test]
fn append_na_pads_dtype_preserving() {
    // a plain column padded on append keeps its dtype and marks the new rows NA
    let mut i = Column::i64(vec![1, 2]);
    i.append_na(2);
    assert_eq!(i.dtype(), DType::I64); // no upcast to float
    assert!(i.is_valid(0) && i.is_valid(1) && !i.is_valid(2) && !i.is_valid(3));
    let mut i32c = Column::i32(vec![7]);
    i32c.append_na(1);
    assert!(i32c.is_valid(0) && !i32c.is_valid(1) && i32c.dtype() == DType::I32);
    let mut b = Column::bool(vec![true]);
    b.append_na(1);
    assert!(b.is_valid(0) && !b.is_valid(1) && b.dtype() == DType::Bool);
    let mut s = Column::str(vec!["a".into()]);
    s.append_na(1);
    assert!(s.is_valid(0) && !s.is_valid(1) && s.dtype() == DType::Utf8);
    let mut d = Column::datetime(vec![100]).unwrap();
    d.append_na(1);
    assert!(d.is_valid(0) && !d.is_valid(1)); // NaT sentinel
    let mut f = Column::f64(vec![1.0]);
    f.append_na(1);
    assert!(f.is_valid(0) && !f.is_valid(1)); // NaN in-band
    let mut f32c = Column::f32(vec![1.0]);
    f32c.append_na(1);
    assert!(f32c.is_valid(0) && !f32c.is_valid(1)); // f32 NaN in-band
                                                    // an existing hole is preserved, the appended rows are added as NA
    let mut i2 = Column::i64_masked(vec![1, 0], Validity::from_valid_iter(2, [true, false]).unwrap());
    i2.append_na(1);
    assert!(i2.is_valid(0) && !i2.is_valid(1) && !i2.is_valid(2) && i2.null_count() == 2);
}

#[test]
fn na_logical_kleene_and_not() {
    let b = Column::bool_masked(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    ); // T,F,NA
    let t = Column::bool(vec![true, true, true]);
    let f = Column::bool(vec![false, false, false]);
    let mut budget = crate::MemoryBudget::tracked();
    // Kleene AND: NA & True = NA, NA & False = False
    assert_na(&b.logical_in_budget(Operand::Column(&t), BoolOp::And, &mut budget).unwrap(), &[1.0, 0.0, f64::NAN]);
    assert_na(&b.logical_in_budget(Operand::Column(&f), BoolOp::And, &mut budget).unwrap(), &[0.0, 0.0, 0.0]);
    // Kleene OR: NA | True = True, NA | False = NA
    assert_na(&b.logical_in_budget(Operand::Column(&t), BoolOp::Or, &mut budget).unwrap(), &[1.0, 1.0, 1.0]);
    assert_na(&b.logical_in_budget(Operand::Column(&f), BoolOp::Or, &mut budget).unwrap(), &[1.0, 0.0, f64::NAN]);
    // XOR: missing if either is missing
    assert_na(&b.logical_in_budget(Operand::Column(&t), BoolOp::Xor, &mut budget).unwrap(), &[0.0, 1.0, f64::NAN]);
    // NOT propagates NA
    assert_na(&b.not().unwrap(), &[0.0, 1.0, f64::NAN]);
    // Integer complement preserves width. An explicit cast enables Kleene logic.
    let i = Column::i64(vec![1, 0, 5]);
    assert_eq!(i.not().unwrap(), Column::i64(vec![-2, -1, -6]));
    assert!(matches!(b.logical_in_budget(Operand::Column(&i), BoolOp::And, &mut budget), Err(VolasError::DType(message))
        if message.contains("convert explicitly")));
    assert_na(&b.logical_in_budget(Operand::Column(&i.cast(DType::Bool).unwrap()), BoolOp::And, &mut budget).unwrap(), &[1.0, 0.0, f64::NAN]);
}

#[test]
fn na_cast_int_bool_carries_validity() {
    let i = na_i64(&[1, 0, 3], &[true, false, true]); // 1, NA, 3
    assert_eq!(i.cast(DType::I32).unwrap().dtype(), DType::I32);
    assert_na(&i.cast(DType::I32).unwrap(), &[1.0, f64::NAN, 3.0]);
    assert_na(&i.cast(DType::Bool).unwrap(), &[1.0, f64::NAN, 1.0]);
    assert_na(&i.cast(DType::F64).unwrap(), &[1.0, f64::NAN, 3.0]); // int+NA -> float (NaN)
    let i32c = Column::i32_masked(
        vec![1, 0, 5],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    assert_eq!(i32c.cast(DType::I64).unwrap().dtype(), DType::I64);
    assert_na(&i32c.cast(DType::I64).unwrap(), &[1.0, f64::NAN, 5.0]);
    assert_na(&i32c.cast(DType::Bool).unwrap(), &[1.0, f64::NAN, 1.0]);
    let b = Column::bool_masked(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    );
    assert_na(&b.cast(DType::I64).unwrap(), &[1.0, f64::NAN, 0.0]);
    assert_na(&b.cast(DType::I32).unwrap(), &[1.0, f64::NAN, 0.0]);
    // a present out-of-range i64 -> i32 errors (a missing one never does)
    assert!(Column::i64(vec![3_000_000_000]).cast(DType::I32).is_err());
    let float_nan = nullable_f32([Some(1.0), Some(0.0), Some(f32::NAN), None]);
    assert!(matches!(float_nan.cast(DType::Bool), Err(VolasError::InvalidCastValue(_))));
    let float = nullable_f32([Some(1.0), Some(0.0), Some(f32::INFINITY), None]);
    assert_eq!(float.cast(DType::Bool).unwrap(), Column::bool_from_options([Some(true), Some(false), Some(true), None]));
}

#[test]
fn na_str_carries_validity() {
    let s = Column::str_masked(
        vec!["a".into(), String::new(), "c".into()],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    ); // a, NA, c
    assert!(s.is_valid(0) && !s.is_valid(1) && s.is_valid(2) && s.null_count() == 1);
    // shift keeps str with an NA gap: [NA, a, NA] (the trailing NA was already missing)
    let sh = s.shift(1).unwrap();
    assert_eq!(sh.dtype(), DType::Utf8);
    assert!(!sh.is_valid(0) && sh.is_valid(1) && !sh.is_valid(2));
    assert_eq!(sh.str_at(1).unwrap(), "a");
    // slice / take carry validity
    let mut budget = crate::MemoryBudget::tracked();
    assert!(!s.slice_in_budget(1, 3, &mut budget).unwrap().is_valid(0) && s.slice_in_budget(1, 3, &mut budget).unwrap().is_valid(1));
    assert!(!s.take(&[1, 0]).unwrap().is_valid(0) && s.take(&[1, 0]).unwrap().is_valid(1));
    // append concatenates validity
    let mut a = Column::str_masked(
        vec!["x".into(), String::new()],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    );
    a.append_in_budget(&Column::str(vec!["y".into()]), &mut budget).unwrap();
    assert!(a.len() == 3 && a.is_valid(0) && !a.is_valid(1) && a.is_valid(2));
    // int + NA -> str carries the missing cell
    let i = na_i64(&[1, 0, 3], &[true, false, true])
        .cast(DType::Utf8)
        .unwrap();
    assert_eq!(i.dtype(), DType::Utf8);
    assert!(!i.is_valid(1) && i.null_count() == 1);
}

#[test]
fn truth_values_carry_validity() {
    // validity-aware truth rule: an NA cell is never a present truth value, whatever its payload;
    // a valid float NaN follows Python truthiness (`bool(float('nan')) is True`).
    let f = Column::f64(vec![f64::NAN, 0.0, 2.0]);
    assert_eq!((0..3).map(|i| f.truth_at(i)).collect::<Vec<_>>(), [Some(true), Some(false), Some(true)]);
    let i = Column::i64_masked(vec![7, 0], Validity::from_valid_iter(2, [false, true]).unwrap());
    assert_eq!(i.not().unwrap(), Column::i64_masked(vec![0, -1], Validity::from_valid_iter(2, [false, true]).unwrap()));
    let s = Column::str(vec![String::new(), "x".into()]);
    assert_eq!((s.truth_at(0), s.truth_at(1)), (Some(false), Some(true)));
    assert_eq!({ let values = vec![i64::MIN, 5]; let valid = crate::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }.truth_at(0), None);
    let t = Column::bool(vec![true, false, true]);
    let dtype_error = |result| {
        assert!(matches!(result, Err(VolasError::DType(message))
            if message == "bitwise operands require boolean or integer dtype"));
    };
    let mut budget = crate::MemoryBudget::tracked();
    dtype_error(t.logical_in_budget(Operand::Column(&f), BoolOp::And, &mut budget));
    dtype_error(Column::bool(vec![false, true, false]).logical_in_budget(Operand::Column(&f), BoolOp::Or, &mut budget));
    dtype_error(t.logical_in_budget(Operand::Column(&f), BoolOp::Xor, &mut budget));
}

#[test]
fn na_of_and_repeat_first_admit_combined_bytes_across_all_dtypes() {
    let mut budget = crate::MemoryBudget::tracked();
    let repeat_first = |col: &Column, len: usize| {
        let mut b = crate::MemoryBudget::tracked();
        let mut scope = b.scope();
        let out = {
            let mut sink = scope.sink("repeat_first");
            col.repeat_first_in(len, &mut sink)
        };
        if out.is_ok() { scope.commit(); }
        out
    };
    let host = crate::host_memory();
    let over_u8 = usize::try_from(host).unwrap_or(usize::MAX).saturating_add(1);
    let exact_i64 = usize::try_from(host / 8).unwrap();
    for dtype in [
        DType::F64,
        DType::F32,
        DType::I64,
        DType::I32,
        DType::Bool,
        DType::Utf8,
        DType::Datetime,
    ] {
        // Every dtype builds cleanly at 0 and 2 rows, and refuses over-host and usize::MAX without allocating.
        let zero = Column::na_of_in_budget(dtype, 0, &mut budget).unwrap();
        assert_eq!((zero.dtype(), zero.len(), zero.null_count()), (dtype, 0, 0));
        let two = Column::na_of_in_budget(dtype, 2, &mut budget).unwrap();
        assert_eq!((two.dtype(), two.len(), two.null_count()), (dtype, 2, 2));
        assert!(matches!(Column::na_of_in_budget(dtype, over_u8, &mut budget), Err(VolasError::Memory(f)) if f.message.contains("physical memory")), "{dtype} {over_u8}");
        let expected_role = if dtype == DType::Utf8 { "string offsets" } else { "buffer values" };
        assert!(
            matches!(
                Column::na_of_in_budget(dtype, usize::MAX, &mut budget),
                Err(VolasError::Overflow(m)) if m == format!("cannot reserve {expected_role}: capacity overflow")
            ),
            "{dtype}"
        );
    }
    // Nullable value + validity combined bytes: values alone fit host_memory(), validity pushes past it.
    assert!(matches!(Column::na_of_in_budget(DType::I64, exact_i64, &mut budget), Err(VolasError::Memory(f)) if f.message.contains("physical memory")));
    assert!(matches!(Column::na_of_in_budget(DType::Utf8, exact_i64, &mut budget), Err(VolasError::Memory(f)) if f.message.contains("physical memory")));
    // Broadcasting a missing cell goes through the same na_of owner and admission rule.
    let one_na_i64 = Column::na_of_in_budget(DType::I64, 1, &mut budget).unwrap();
    assert_eq!(repeat_first(&one_na_i64, 3).unwrap(), Column::na_of_in_budget(DType::I64, 3, &mut budget).unwrap());
    assert!(matches!(repeat_first(&one_na_i64, exact_i64), Err(VolasError::Memory(f)) if f.message.contains("physical memory")));
    let one_na_str = Column::na_of_in_budget(DType::Utf8, 1, &mut budget).unwrap();
    assert_eq!(repeat_first(&one_na_str, 2).unwrap(), Column::na_of_in_budget(DType::Utf8, 2, &mut budget).unwrap());
    // Valid-scalar broadcast still retains dtype and value across numeric arms.
    assert_eq!(repeat_first(&Column::i64(vec![9]), 2).unwrap(), Column::i64(vec![9, 9]));
    assert_eq!(repeat_first(&Column::f64(vec![1.5]), 2).unwrap(), Column::f64(vec![1.5, 1.5]));
}

#[test]
fn empty_string_scatter_preserves_destination_storage() {
    let mut column = Column::str(vec!["original".to_owned()]);
    let values = Column::str(vec!["replacement".to_owned()]);
    let storage = column.storage_identity();

    column.scatter_in_budget(&[], &values, &mut crate::MemoryBudget::tracked()).unwrap();

    assert_eq!(column.storage_identity(), storage);
    assert!(column.equals(&Column::str(vec!["original".to_owned()])));
}

#[test]
fn arith_missing_scalar_preserves_result_dtype_and_plan_width() {
    let mut budget = MemoryBudget::tracked();
    let i32_col = Column::i32(vec![1, 2, 3]);
    let na_i32 = Column::na_of_in_budget(DType::I32, 1, &mut budget).unwrap();
    let na_f64 = Column::na_of_in_budget(DType::F64, 1, &mut budget).unwrap();

    // True division of int32 by missing scalar yields float64, not int32.
    let div_out = i32_col
        .arith_in_budget(Operand::Cell { cell: &na_i32, reflected: false }, ArithOp::Div, &mut budget)
        .unwrap();
    assert_eq!(div_out.dtype(), DType::F64);
    assert_eq!(div_out.len(), 3);
    assert_eq!(div_out.null_count(), 3);

    // Reflected division of missing scalar by int32 also yields float64.
    let rdiv_out = i32_col
        .arith_in_budget(Operand::Cell { cell: &na_i32, reflected: true }, ArithOp::Div, &mut budget)
        .unwrap();
    assert_eq!(rdiv_out.dtype(), DType::F64);
    assert_eq!(rdiv_out.null_count(), 3);

    // Addition of int32 with missing float64 cell promotes to float64.
    let add_out = i32_col
        .arith_in_budget(Operand::Cell { cell: &na_f64, reflected: false }, ArithOp::Bin(BinOp::Add), &mut budget)
        .unwrap();
    assert_eq!(add_out.dtype(), DType::F64);
    assert_eq!(add_out.null_count(), 3);
}

#[test]
fn fillna_rejects_non_numeric_columns_even_without_missing_cells() {
    let text = Column::str(vec!["a".to_owned(), "b".to_owned()]);
    assert!(matches!(fill_missing_cells(&text, &Column::f64(vec![0.0])), Err(VolasError::DType(_))));

    let stamps = Column::datetime(vec![1_000, 2_000]).unwrap();
    assert!(matches!(fill_missing_cells(&stamps, &Column::f64(vec![0.0])), Err(VolasError::DType(_))));
}

#[test]
fn cumulative_raise_waits_until_a_nan_participates_in_an_emitted_prefix() {
    let options = crate::ReductionOptions {
        skipna: true, min_count: 3, nan_policy: crate::NanPolicy::Raise,
    };
    let mut budget = crate::MemoryBudget::with_cap(4096);
    for operation in [crate::Reduction::Sum, crate::Reduction::Prod, crate::Reduction::Min, crate::Reduction::Max] {
        let below = nullable_f64([Some(7.0), Some(f64::NAN), None]);
        let out = below.cumulatively_reduce(operation, options, &mut budget).unwrap();
        assert_eq!(out.null_count(), 3);
        let before = budget.ledger().committed();
        let qualifies = nullable_f64([Some(7.0), Some(f64::NAN), Some(8.0)]);
        assert!(matches!(
            qualifies.cumulatively_reduce(operation, options, &mut budget),
            Err(crate::VolasError::Value(message)) if message == "reduction input contains NaN",
        ));
        assert_eq!(budget.ledger().committed(), before);
        let blocked = nullable_f64([None, Some(f64::NAN), Some(8.0), Some(9.0)]);
        let strict = crate::ReductionOptions { skipna: false, ..options };
        assert_eq!(blocked.cumulatively_reduce(operation, strict, &mut budget).unwrap().null_count(), 4);
    }
}

#[test]
fn all_numeric_and_endpoint_folds_defer_nan_until_their_count_qualifies() {
    let mut budget = crate::MemoryBudget::tracked();
    let values = nullable_f64([Some(5.0), Some(f64::NAN), None, Some(7.0)]);
    for op in [CombineOp::Sum, CombineOp::Min, CombineOp::Max, CombineOp::Keep, CombineOp::Replace] {
        let below = crate::ReductionOptions {
            skipna: true, min_count: 3, nan_policy: crate::NanPolicy::Raise,
        };
        assert!(!values.reduce_selection_in_budget(op, &[0, 1], below, &mut budget).unwrap().is_valid(0));
        assert!(matches!(values.reduce_selection_in_budget(op, &[0, 1, 3], below, &mut budget),
            Err(crate::VolasError::Value(message)) if message == "reduction input contains NaN"));
        let strict = crate::ReductionOptions { skipna: false, min_count: 1, ..below };
        for rows in [[1, 2], [2, 1]] {
            assert!(!values.reduce_selection_in_budget(op, &rows, strict, &mut budget).unwrap().is_valid(0));
        }
        let omit = crate::ReductionOptions { nan_policy: crate::NanPolicy::Omit, min_count: 2, ..below };
        let out = values.reduce_selection_in_budget(op, &[0, 1, 3], omit, &mut budget).unwrap();
        assert!(out.is_valid(0));
        let expected = match op {
            CombineOp::Sum => 12.0,
            CombineOp::Min | CombineOp::Keep => 5.0,
            CombineOp::Max | CombineOp::Replace => 7.0,
            _ => unreachable!(),
        };
        assert_eq!(out.get_f64(0), expected);
    }
}
