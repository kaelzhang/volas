//! The aggregation fold (`ColumnFold` / `reduce_selection`): the support table,
//! the missing-value rule, checked integer sums and lossless sources.

use super::*;
use crate::column::fold::{same_fold_value, ColumnFold};
use crate::ReductionOptions;

fn fold_cells(dtype: DType, op: CombineOp, cells: &[(&Column, usize)]) -> Result<Column> {
    if !op.supports(dtype) {
        return Err(op.unsupported(dtype));
    }
    let budget = MemoryBudget::tracked();
    let mut fold = ColumnFold::<String>::new_funded(dtype, op, ReductionOptions::default(), &budget)?;
    for &(src, row) in cells {
        let slice = src.slice_in_ar7_budget(row, row + 1, &budget)?;
        let converted = if src.dtype() == dtype {
            slice
        } else {
            slice.convert_lossless_funded(dtype, &budget)?
        };
        fold.push_funded(converted.fold_value_at(0), &budget, |s, _| Ok(s.to_string()))?;
    }
    let out = fold.finish_funded(&budget)?;
    let mut res = budget.try_reserve(0, "fold result")?;
    let mut col = Column::na_of_funded(dtype, 1, &mut res)?;
    col.write_fold_value(0, out.as_fold_value())?;
    Ok(col)
}

#[test]
fn column_fold_numeric_ops() {
    // Max / Min / Sum / Replace / Keep, against src = 5.0
    let acc = Column::f64(vec![3.0]);
    let src = Column::f64(vec![5.0]);
    for (op, want) in [
        (CombineOp::Max, 5.0),
        (CombineOp::Min, 3.0),
        (CombineOp::Sum, 8.0),
        (CombineOp::Replace, 5.0),
        (CombineOp::Keep, 3.0),
    ] {
        let c = fold_cells(DType::F64, op, &[(&acc, 0), (&src, 0)]).unwrap();
        assert_eq!(c.get_f64(0), want, "f64 {op:?}");
    }
    // a NaN on either side makes Max / Min NaN (never a skipped value)
    for op in [CombineOp::Max, CombineOp::Min] {
        for (a, b) in [(3.0, f64::NAN), (f64::NAN, 3.0)] {
            let ca = Column::f64(vec![a]);
            let cb = Column::f64(vec![b]);
            let c = fold_cells(DType::F64, op, &[(&ca, 0), (&cb, 0)]).unwrap();
            assert!(c.get_f64(0).is_nan(), "f64 {op:?}");
            let ca = Column::f32(vec![a as f32]);
            let cb = Column::f32(vec![b as f32]);
            let c = fold_cells(DType::F32, op, &[(&ca, 0), (&cb, 0)]).unwrap();
            assert!(c.get_f64(0).is_nan(), "f32 {op:?}");
        }
    }

    // every op (covers the f32 kernel arms).
    let acc32 = Column::f32(vec![3.0]);
    let src32 = Column::f32(vec![5.0]);
    for (op, want) in [
        (CombineOp::Max, 5.0),
        (CombineOp::Min, 3.0),
        (CombineOp::Sum, 8.0),
        (CombineOp::Replace, 5.0),
    ] {
        let c = fold_cells(DType::F32, op, &[(&acc32, 0), (&src32, 0)]).unwrap();
        assert_eq!(c.get_f64(0), want, "f32 {op:?}");
    }

    // Datetime + I32: every supported op.
    for (op, want) in [
        (CombineOp::Max, 5),
        (CombineOp::Min, 3),
        (CombineOp::Sum, 8),
        (CombineOp::Replace, 5),
    ] {
        if op != CombineOp::Sum {
            let a = Column::datetime(vec![3]).unwrap();
            let b = Column::datetime(vec![5]).unwrap();
            let c = fold_cells(DType::Datetime, op, &[(&a, 0), (&b, 0)]).unwrap();
            assert_eq!(c.get_i64(0), want, "datetime {op:?}");
        }
        let a = Column::i32(vec![3]);
        let b = Column::i32(vec![5]);
        let c = fold_cells(DType::I32, op, &[(&a, 0), (&b, 0)]).unwrap();
        assert_eq!(c.get_i64(0), want, "i32 {op:?}");
    }
    // Datetime extrema skip a missing instant on either side.
    for op in [CombineOp::Max, CombineOp::Min] {
        for (a, b) in [(3, i64::MIN), (i64::MIN, 3)] {
            let instant = |value| {
                Column::datetime_with(
                    vec![value],
                    Validity::from_valid_iter(1, [value != i64::MIN]).unwrap(),
                )
                .unwrap()
            };
            let ca = instant(a);
            let cb = instant(b);
            let c = fold_cells(DType::Datetime, op, &[(&ca, 0), (&cb, 0)]).unwrap();
            assert!(c.is_valid(0));
            assert_eq!(c.get_i64(0), 3);
        }
    }
}

#[test]
fn the_fold_support_table_is_owned_by_combine_op() {
    use CombineOp::*;
    use DType::*;
    for dt in [F64, F32, I64, I32, Datetime, Bool, Utf8] {
        assert!(Keep.supports(dt) && Replace.supports(dt), "{dt}");
        assert_eq!(Max.supports(dt), dt.is_numeric() || dt == Datetime, "{dt}");
        assert_eq!(Min.supports(dt), Max.supports(dt), "{dt}");
        assert_eq!(Sum.supports(dt), dt.is_numeric(), "{dt}");
    }
    let d = Column::datetime(vec![3]).unwrap();
    let d5 = Column::datetime(vec![5]).unwrap();
    let err = fold_cells(Datetime, Sum, &[(&d, 0), (&d5, 0)]).unwrap_err();
    assert_eq!(err, VolasError::DType("cannot sum a datetime64[ns] column".into()));
    let b = Column::bool(vec![true]);
    let bf = Column::bool(vec![false]);
    assert_eq!(
        fold_cells(Bool, Max, &[(&b, 0), (&bf, 0)]).unwrap_err(),
        VolasError::DType("cannot max a bool column".into())
    );
    assert_eq!(Min.unsupported(Utf8), VolasError::DType(format!("cannot min a {} column", Utf8)));
}

#[test]
fn an_int_fold_reads_presence_never_the_placeholder() {
    use CombineOp::*;
    let na = |x: i64| Column::i64_masked(vec![x], Validity::from_valid_iter(1, [false]).unwrap());
    let base = Column::i64(vec![-5]);
    let seven = Column::i64(vec![7]);
    for op in [Max, Min, Sum] {
        // A missing source leaves the aggregate unchanged, whatever its payload.
        let c = fold_cells(DType::I64, op, &[(&base, 0), (&na(999), 0)]).unwrap();
        assert_eq!(c, Column::i64(vec![-5]), "{op:?}");
        let c = fold_cells(DType::I64, op, &[(&base, 0), (&na(999), 0), (&seven, 0)]).unwrap();
        let expected = match op { Max => 7, Min => -5, Sum => 2, _ => unreachable!() };
        assert_eq!(c, Column::i64(vec![expected]), "{op:?}");
        let base32 = Column::i32(vec![-5]);
        let na32 = na(0).convert_lossless_funded(DType::I32, &MemoryBudget::tracked()).unwrap();
        let c = fold_cells(DType::I32, op, &[(&base32, 0), (&na32, 0)]).unwrap();
        assert_eq!(c, Column::i32(vec![-5]), "{op:?}");
    }
    // a source of another dtype converts losslessly: 2.0 folds as 2, 2.5 raises
    let one = Column::i64(vec![1]);
    let c = fold_cells(DType::I64, Sum, &[(&one, 0), (&Column::f64(vec![2.0]), 0)]).unwrap();
    assert_eq!(c.get_i64(0), 3);
    let err = fold_cells(DType::I64, Max, &[(&one, 0), (&Column::f64(vec![2.5]), 0)]).unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "{err}");
    assert!(fold_cells(DType::I64, Max, &[(&one, 0), (&Column::f64(vec![1e30]), 0)]).is_err());
}

#[test]
fn column_fold_i64_replace_and_sum_preserve_validity() {
    let two = Column::i64(vec![2]);
    let nine = Column::i64(vec![9]);
    let c = fold_cells(DType::I64, CombineOp::Replace, &[(&two, 0), (&nine, 0)]).unwrap();
    assert_eq!(c.get_i64(0), 9);
    assert!(c.is_valid(0));
    let na = Column::i64_masked(vec![0], Validity::from_valid_iter(1, [false]).unwrap());
    let c = fold_cells(DType::I64, CombineOp::Replace, &[(&two, 0), (&na, 0)]).unwrap();
    assert_eq!(c, Column::i64(vec![2]));
    let c = fold_cells(DType::I64, CombineOp::Replace, &[(&na, 0)]).unwrap();
    assert!(!c.is_valid(0));
    let five = Column::i64(vec![5]);
    let c = fold_cells(DType::I64, CombineOp::Sum, &[(&two, 0), (&five, 0)]).unwrap();
    assert_eq!(c.get_i64(0), 7);
    assert!(c.is_valid(0));
}

#[test]
fn bool_and_str_fold_their_first_and_last() {
    use CombineOp::*;
    let f = Column::bool(vec![false]);
    let t = Column::bool(vec![true]);
    let bna = Column::bool_from_options([None]);
    let b = fold_cells(DType::Bool, Replace, &[(&f, 0), (&t, 0)]).unwrap();
    assert_eq!(b.truth_at(0), Some(true));
    let b = fold_cells(DType::Bool, Keep, &[(&t, 0), (&f, 0)]).unwrap();
    assert_eq!(b.truth_at(0), Some(true));
    let b = fold_cells(DType::Bool, Keep, &[(&bna, 0), (&t, 0)]).unwrap();
    assert_eq!(b.truth_at(0), Some(true), "first skips a missing input");
    let sa = Column::str(vec!["a".into()]);
    let sz = Column::str(vec!["z".into()]);
    let sna = Column::str_from_options_funded([None].into_iter(), &mut MemoryBudget::tracked().try_reserve(0, "str").unwrap()).unwrap();
    let s = fold_cells(DType::Utf8, Replace, &[(&sa, 0), (&sz, 0)]).unwrap();
    assert_eq!(s.str_at(0), Some("z"));
    let s = fold_cells(DType::Utf8, Replace, &[(&sz, 0), (&sna, 0)]).unwrap();
    assert_eq!(s.str_at(0), Some("z"));
    let s = fold_cells(DType::Utf8, Replace, &[(&sna, 0)]).unwrap();
    assert!(!s.is_valid(0));
    assert_eq!(Max.unsupported(DType::Bool), VolasError::DType("cannot max a bool column".into()));
    assert_eq!([Keep, Replace, Max, Min, Sum].map(CombineOp::name), ["first", "last", "max", "min", "sum"]);
}

#[test]
fn one_pass_reduce_selection_equals_column_fold() {
    use CombineOp::*;
    let na = |n: usize, at: usize| Validity::from_valid_iter(n, (0..n).map(|i| i != at)).unwrap();
    let srcs = [
        Column::f64(vec![3.0, 9.0, 1.0, 4.0]),
        Column::f64(vec![3.0, f64::NAN, 1.0, 4.0]),
        Column::f32(vec![3.0, 9.0, 1.0, 4.0]),
        Column::i64(vec![3, 9, 1, 4]),
        Column::i64_masked(vec![0, 9, 1, 4], na(4, 0)),
        Column::i32_masked(vec![3, 9, 0, 4], na(4, 2)),
        Column::datetime(vec![3, 9, 1, 4]).unwrap(),
        {
            let values = vec![3, 9, i64::MIN, 4];
            let valid = crate::Validity::from_valid_iter(
                values.len(),
                values.iter().map(|&value| value != i64::MIN),
            )
            .unwrap();
            Column::datetime_with(values, valid).unwrap()
        },
        Column::bool_masked(vec![true, false, true, true], na(4, 3)),
        Column::bool(vec![true, false, true, false]),
        Column::str(vec!["a".into(), "b".into(), "c".into(), "d".into()]),
    ];
    for src in &srcs {
        for op in [Keep, Replace, Max, Min, Sum] {
            if !op.supports(src.dtype()) {
                continue;
            }
            for rows in [vec![0, 1, 2, 3], vec![1, 3], vec![2]] {
                let one = src.reduce_selection_funded(op, &rows, ReductionOptions::default(), &MemoryBudget::tracked()).unwrap();
                let pairs: Vec<(&Column, usize)> = rows.iter().map(|&r| (src, r)).collect();
                let streamed = fold_cells(src.dtype(), op, &pairs).unwrap();
                assert!(one.equals(&streamed), "{} {op:?} {rows:?}", src.dtype());
            }
        }
    }
    // another source dtype folds row by row through the lossless conversion
    let f = Column::f64(vec![2.0, 3.0]);
    let c = fold_cells(DType::I64, Sum, &[(&f, 0), (&f, 1)]).unwrap();
    assert_eq!(c, Column::i64(vec![5]));
    let bad = Column::f64(vec![2.0, 3.5]);
    assert!(fold_cells(DType::I64, Sum, &[(&bad, 0), (&bad, 1)]).is_err());
}

#[test]
fn first_and_last_propagate_valid_nan_and_skip_missing() {
    use CombineOp::*;
    let one = Column::f64(vec![1.0]);
    let nan = Column::f64(vec![f64::NAN]);
    let two = Column::f64(vec![2.0]);
    for op in [Keep, Replace] {
        let c = fold_cells(DType::F64, op, &[(&one, 0), (&nan, 0)]).unwrap();
        assert!(c.get_f64(0).is_nan(), "{op:?}");
        let c = fold_cells(DType::F64, op, &[(&one, 0), (&nan, 0), (&two, 0)]).unwrap();
        assert!(c.get_f64(0).is_nan(), "{op:?} sticky");
        let d1 = Column::datetime(vec![1]).unwrap();
        let dna = Column::datetime_with(
            vec![i64::MIN],
            Validity::from_valid_iter(1, [false]).unwrap(),
        )
        .unwrap();
        let d = fold_cells(DType::Datetime, op, &[(&d1, 0), (&dna, 0)]).unwrap();
        assert!(d.is_valid(0));
        assert_eq!(d.get_i64(0), 1, "{op:?}");
        let i1 = Column::i32(vec![1]);
        let ina = Column::i32_masked(vec![9], Validity::from_valid_iter(1, [false]).unwrap());
        let i = fold_cells(DType::I32, op, &[(&i1, 0), (&ina, 0)]).unwrap();
        assert_eq!(i, Column::i32(vec![1]), "{op:?}");
    }
}

#[test]
fn single_value_fold_is_the_aggregate_of_one_value() {
    use CombineOp::*;
    for (op, x, want) in [
        (Max, 5.0, 5.0),
        (Max, f64::NAN, f64::NAN),
        (Min, f64::NAN, f64::NAN),
        (Sum, 2.5, 2.5),
        (Keep, 7.0, 7.0),
        (Replace, f64::NAN, f64::NAN),
    ] {
        let src = Column::f64(vec![x]);
        let c = fold_cells(DType::F64, op, &[(&src, 0)]).unwrap();
        let got = c.get_f64(0);
        assert!(got == want || (got.is_nan() && want.is_nan()), "{op:?} {x}");
    }
    let f32_5 = Column::f32(vec![5.0]);
    for (op, want) in [(Max, 5.0), (Min, 5.0), (Sum, 5.0), (Keep, 5.0)] {
        let c = fold_cells(DType::F32, op, &[(&f32_5, 0)]).unwrap();
        assert_eq!(c.get_f64(0), want, "f32 {op:?}");
    }
    let na = Column::i64_masked(vec![3], Validity::from_valid_iter(1, [false]).unwrap());
    let i32_4 = Column::i32(vec![4]);
    for op in [Keep, Replace, Max, Sum] {
        let c = fold_cells(DType::I64, op, &[(&na, 0)]).unwrap();
        assert!(!c.is_valid(0), "i64 {op:?}");
        let c = fold_cells(DType::I32, op, &[(&na, 0)]).unwrap();
        assert!(!c.is_valid(0), "i32 {op:?}");
        let c = fold_cells(DType::I32, op, &[(&i32_4, 0)]).unwrap();
        assert_eq!((c.get_i64(0), c.is_valid(0)), (4, true), "i32 {op:?}");
    }
    let d9 = Column::datetime(vec![9]).unwrap();
    let c = fold_cells(DType::Datetime, Min, &[(&d9, 0)]).unwrap();
    assert_eq!(c.get_i64(0), 9);
    let bt = Column::bool(vec![true]);
    let b = fold_cells(DType::Bool, Keep, &[(&bt, 0)]).unwrap();
    assert_eq!(b.truth_at(0), Some(true));
    let sna = Column::str_from_options_funded([None].into_iter(), &mut MemoryBudget::tracked().try_reserve(0, "str").unwrap()).unwrap();
    let s = fold_cells(DType::Utf8, Replace, &[(&sna, 0)]).unwrap();
    assert!(!s.is_valid(0));
    let sb = Column::str(vec!["b".into()]);
    let s = fold_cells(DType::Utf8, Replace, &[(&sb, 0)]).unwrap();
    assert_eq!((s.str_at(0), s.is_valid(0)), (Some("b"), true));
}

#[test]
fn an_integer_fold_never_wraps() {
    use CombineOp::*;
    let overflow = |r: Result<Column>| matches!(r, Err(VolasError::Overflow(_)));
    let max64 = Column::i64(vec![i64::MAX]);
    let one64 = Column::i64(vec![1]);
    assert!(overflow(fold_cells(DType::I64, Sum, &[(&max64, 0), (&one64, 0)])));
    let max32 = Column::i32(vec![i32::MAX]);
    let one32 = Column::i32(vec![1]);
    assert!(overflow(fold_cells(DType::I32, Sum, &[(&max32, 0), (&one32, 0)])));
    let big64 = Column::i64(vec![1 << 40]);
    assert!(overflow(fold_cells(DType::I32, Replace, &[(&max32, 0), (&big64, 0)])));
    assert!(overflow(fold_cells(DType::I32, Keep, &[(&big64, 0)])));
    // Canceling intermediate overflow in i128 succeeds when final sum fits.
    let neg1 = Column::i64(vec![-1]);
    let c = fold_cells(DType::I64, Sum, &[(&max64, 0), (&one64, 0), (&neg1, 0)]).unwrap();
    assert_eq!(c.get_i64(0), i64::MAX);
}

#[test]
fn unchanged_missing_float_folds_keep_shared_buffers_and_facts() {
    for op in [CombineOp::Keep, CombineOp::Replace, CombineOp::Max, CombineOp::Min, CombineOp::Sum] {
        for col in [Column::f64(vec![1., 2., 3., f64::NAN]), Column::f32(vec![1., 2., 3., f32::NAN])] {
            let input = Column::i64(vec![4])
                .convert_lossless_funded(col.dtype(), &MemoryBudget::tracked())
                .unwrap();
            assert!(col.has_nan());
            assert!(col.has_nonfinite());
            let folded = fold_cells(col.dtype(), op, &[(&col, 3), (&input, 0)]).unwrap();
            assert!(same_fold_value(col.fold_value_at(3), folded.fold_value_at(0)), "{op:?}");
            assert_eq!(col.known_has_nonfinite(), Some(true), "{op:?}");
            assert_eq!(col.known_has_nan(), Some(true), "{op:?}");
        }
    }
}
