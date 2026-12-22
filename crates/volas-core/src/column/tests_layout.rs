//! The column's own invariants at its boundaries: a validity mask covers exactly
//! its values, two-column operations check their lengths, equality reads presence
//! (never a missing payload), and a write stores another dtype only losslessly.

use super::*;

fn na(len: usize, missing: &[usize]) -> Validity {
    Validity::from_valid_iter(len, (0..len).map(|i| !missing.contains(&i))).unwrap()
}

#[test]
fn a_checked_constructor_rejects_a_mask_of_another_length() {
    let shape = |r: Result<Column>| matches!(r, Err(VolasError::Shape(_)));
    assert!(shape(Column::i64_with(vec![1, 2], na(3, &[1]))));
    assert!(shape(Column::i32_with(vec![1, 2, 3, 4], na(3, &[1]))));
    assert!(shape(Column::bool_with(vec![true], na(3, &[0]))));
    assert!(shape(Column::str_with(vec!["a".into()], na(2, &[1]))));
    // a dense mask fits any length; a covering bitmap is accepted
    assert_eq!(Column::i64_with(vec![1, 2], Validity::dense()).unwrap(), Column::i64(vec![1, 2]));
    let ok = Column::bool_with(vec![true, false], na(2, &[1])).unwrap();
    assert!(ok.is_valid(0) && !ok.is_valid(1));
    assert!(Validity::dense().covers(7) && na(3, &[0]).covers(3) && !na(3, &[0]).covers(4));
}

#[test]
fn a_frame_rejects_a_column_whose_mask_does_not_cover_it() {
    let err = Column::i64_with(vec![1, 2, 3], na(97, &[5])).unwrap_err();
    assert_eq!(
        err,
        VolasError::Shape("validity mask covers 97 values but the column has 3".into())
    );
    assert!(Column::f64(vec![1.0]).check_layout().is_ok());
    let df_err = crate::DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0]), Column::i64(vec![1, 2])],
        None,
    )
    .unwrap_err();
    assert!(matches!(df_err, VolasError::Shape(_)));
    // nor through set_column_funded, which leaves the frame unchanged
    let mut df = crate::DataFrame::new(vec!["a".into()], vec![Column::f64(vec![1.0, 2.0, 3.0])], None).unwrap();
    let short_col = Column::i64_with(vec![1, 2], na(2, &[1])).unwrap();
    assert!(matches!(
        df.set_column_funded("x", short_col, &crate::MemoryBudget::tracked()),
        Err(VolasError::Shape(_))
    ));
    assert_eq!(df.width(), 1);
}

#[test]
fn a_shared_datetime_payload_is_checked_under_each_validity_view() {
    let values = Buffer::from_vec(vec![i64::MIN, 2]);
    let masked = Column::from_datetime_buffer(values.clone(), na(2, &[0])).unwrap();
    let names = vec!["x".into(), "y".into()];
    let accepted = crate::DataFrame::new(names, vec![masked.clone(), masked], None).unwrap();
    assert_eq!(accepted.width(), 2);
    let error = Column::from_datetime_buffer(values, Validity::dense()).unwrap_err();
    assert_eq!(error, VolasError::Overflow("datetime epoch is out of range".into()));
}

#[test]
fn optional_cells_build_a_column_whose_layout_holds() {
    let c = Column::i64_from_options([Some(4), None, Some(6)]);
    assert_eq!((c.len(), c.null_count(), c.get_i64(2)), (3, 1, 6));
    let b = Column::bool_from_options(vec![None, Some(true)]);
    assert_eq!((b.null_count(), b.truth_at(1)), (1, Some(true)));
    let s = Column::str_from_options_funded([Some("a"), None].into_iter(), &mut MemoryBudget::tracked().try_reserve(0, "str").unwrap()).unwrap();
    assert_eq!((s.str_at(0), s.is_valid(1)), (Some("a"), false));
    for col in [c, b, s] {
        col.check_layout().unwrap();
    }
}

#[test]
fn a_missing_mask_is_checked_and_applied_in_each_dtype() {
    let mask = [false, true];
    let cols = [
        Column::f64(vec![1.0, 2.0]),
        Column::f32(vec![1.0, 2.0]),
        Column::i64(vec![1, 2]),
        Column::i32(vec![1, 2]),
        Column::bool(vec![true, true]),
        Column::str(vec!["a".into(), "b".into()]),
        Column::datetime(vec![1, 2]).unwrap(),
    ];
    for col in cols {
        let out = col.with_missing_mask(&mask).unwrap();
        assert_eq!((out.dtype(), out.is_valid(0), out.is_valid(1)), (col.dtype(), true, false));
        assert_eq!(out.validity_mask(false).unwrap(), mask);
        assert_eq!(out.validity_mask(true).unwrap(), [true, false]);
        assert_eq!(out.slice_in_budget(1, 2, &MemoryBudget::tracked()).unwrap().validity_mask(false).unwrap(), [true]);
        let err = col.with_missing_mask(&[false; 3]).unwrap_err();
        assert_eq!(err, VolasError::Shape("missing mask has 3 entries but the column has 2".into()));
    }
}

#[test]
fn select_checks_every_length_before_reading() {
    let a = Column::i64(vec![1, 2, 3]);
    let shape = |r: Result<Column>| matches!(r, Err(VolasError::Shape(_)));
    assert!(shape(select_aligned(&a, &[true, false, true], &Column::i64(vec![9]))));
    assert!(shape(select_aligned(&a, &[true], &Column::i64(vec![7, 8, 9]))));
    assert!(shape(select_aligned(&a, &[true; 5], &Column::f64(vec![0.0; 3]))));
    assert_eq!(
        select_aligned(&a, &[true, false, true], &Column::i64(vec![7, 8, 9])).unwrap(),
        Column::i64(vec![1, 8, 3])
    );
}

#[test]
fn equality_compares_presence_never_a_missing_payload() {
    let a = Column::i64_masked(vec![0, 5], na(2, &[0]));
    let b = Column::i64_masked(vec![7, 5], na(2, &[0]));
    assert!(a.equals(&b));
    assert!(!a.equals(&Column::i64(vec![0, 5]))); // presence differs
    assert!(!a.equals(&Column::i64(vec![0]))); // length differs
    assert!(!a.equals(&Column::f64(vec![f64::NAN, 5.0]))); // dtype differs
    let pairs = [
        (Column::i32_masked(vec![1, 2], na(2, &[1])), Column::i32_masked(vec![1, 9], na(2, &[1]))),
        (Column::bool_masked(vec![true, true], na(2, &[1])), Column::bool_masked(vec![true, false], na(2, &[1]))),
        (Column::str_masked(vec!["a".into(), "x".into()], na(2, &[1])), Column::str_masked(vec!["a".into(), "y".into()], na(2, &[1]))),
        (Column::f64(vec![1.0, f64::NAN]), Column::f64(vec![1.0, f64::NAN])),
        (Column::f32(vec![1.0, f32::NAN]), Column::f32(vec![1.0, f32::NAN])),
        ({ let values = vec![1, i64::MIN]; let valid = crate::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }, { let values = vec![1, i64::MIN]; let valid = crate::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }),
    ];
    for (x, y) in pairs {
        assert!(x.equals(&y), "{}", x.dtype());
    }
    assert!(!Column::datetime(vec![1]).unwrap().equals(&Column::datetime(vec![2]).unwrap()));
}

#[test]
fn scatter_stores_another_dtype_only_losslessly() {
    let big = (1i64 << 53) + 1;
    let f = Column::f64(vec![0.0, 0.0]);
    assert!(matches!(f.scattered(&[0], &Column::i64(vec![big])), Err(VolasError::PrecisionLoss(_))));
    assert_eq!(f.scattered(&[1], &Column::i64(vec![1 << 53])).unwrap(), Column::f64(vec![0.0, 9007199254740992.0]));
    let g = Column::f32(vec![0.0]);
    assert!(matches!(g.scattered(&[0], &Column::f64(vec![1e300])), Err(VolasError::Overflow(_))));
    assert!(matches!(g.scattered(&[0], &Column::i64(vec![(1 << 24) + 1])), Err(VolasError::PrecisionLoss(_))));
    let i = Column::i32(vec![0, 0]);
    assert!(matches!(i.scattered(&[0], &Column::i64(vec![1 << 40])), Err(VolasError::Overflow(_))));
    let out = i.scattered(&[0, 1], &nullable_f64([Some(3.0), None])).unwrap();
    assert_eq!((out.get_i64(0), out.is_valid(1)), (3, false));
}

#[test]
fn row_order_is_exact_and_missing_aware() {
    use std::cmp::Ordering::*;
    fn order_rows(left: &Column, right: &Column) -> Result<Vec<Option<std::cmp::Ordering>>> {
        if left.len() != right.len() {
            return Err(VolasError::Shape(format!("operand lengths differ: {} vs {}", left.len(), right.len())));
        }
        let pair = super::pair::Pair::of(left, Operand::Column(right));
        pair.check_comparable()?;
        let mut out = Vec::with_capacity(left.len());
        pair.for_each_order(|order| out.push(order));
        Ok(out)
    }
    let big = (1i64 << 53) + 1;
    let a = Column::i64_masked(vec![big, 1, 5], na(3, &[1]));
    let b = Column::f64(vec![9007199254740992.0, 1.0, f64::NAN]);
    assert_eq!(order_rows(&a, &b).unwrap().as_slice(), &[Some(Greater), None, None]);
    assert_eq!(order_rows(&b, &a).unwrap().as_slice(), &[Some(Less), None, None]);
    let s = Column::str(vec!["b".into()]);
    assert_eq!(order_rows(&s, &Column::str(vec!["a".into()])).unwrap().as_slice(), &[Some(Greater)]);
    assert!(matches!(order_rows(&s, &a), Err(VolasError::Shape(_))));
    assert!(matches!(order_rows(&s, &Column::f64(vec![1.0])), Err(VolasError::DType(_))));
}

#[test]
fn reduction_scalars_keep_bool_and_missing() {
    use crate::{BoolReduction, DataFrame, Reduction, ReductionOptions};
    let budget = crate::MemoryBudget::tracked();
    let bool_df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::bool(vec![true, false]), Column::bool_from_options([Some(false), None])],
        None,
    )
    .unwrap();
    let bools = bool_df.reduce_bool_columns_funded(BoolReduction::Any, false, &budget).unwrap().into_data();
    assert_eq!((bools.dtype(), bools.truth_at(0), bools.is_valid(1)), (DType::Bool, Some(true), false));
    let mixed_df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::bool(vec![true, true]), Column::i64(vec![3, 5])],
        None,
    )
    .unwrap();
    let mixed = mixed_df.reduce_columns_funded(Reduction::Min, ReductionOptions::default(), &budget).unwrap().into_data();
    assert_eq!(mixed, Column::i64(vec![1, 3]));
    let ints_df = DataFrame::new(vec!["a".into()], vec![Column::i64_from_options([None])], None).unwrap();
    let ints = ints_df.reduce_columns_funded(Reduction::Min, ReductionOptions::default(), &budget).unwrap().into_data();
    assert!(!ints.is_valid(0));
}

#[test]
fn concatenated_cells_keep_a_shared_dtype_or_take_the_supertype_exactly() {
    let budget = crate::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "join").unwrap();
    let b1 = Column::bool(vec![true]);
    let b2 = Column::bool_from_options([None, Some(false)]);
    let bools = Column::join_segments_funded(&[(&b1, 0, 1), (&b2, 0, 2)], 0, &mut res).unwrap();
    assert_eq!((bools.dtype(), bools.len(), bools.is_valid(1)), (DType::Bool, 3, false));
    let i1 = Column::i64(vec![1 << 53]);
    let mixed = Column::join_segments_funded(&[(&i1, 0, 1), (&b1, 0, 1)], 0, &mut res).unwrap();
    assert_eq!(mixed, Column::i64(vec![1 << 53, 1]));
    let f1 = Column::f64(vec![0.5]);
    let i2 = Column::i64(vec![2]);
    let floats = Column::join_segments_funded(&[(&f1, 0, 1), (&i2, 0, 1)], 0, &mut res).unwrap();
    assert_eq!(floats, Column::f64(vec![0.5, 2.0]));
    let big = Column::i64(vec![(1 << 53) + 1]);
    assert!(Column::join_segments_funded(&[(&f1, 0, 1), (&big, 0, 1)], 0, &mut res).is_err());
    drop(res);
    let segments: [(&Column, usize, usize); 0] = [];
    let join_budget = MemoryBudget::tracked();
    let mut join_res = join_budget.try_reserve(0, "join").unwrap();
    let none = Column::join_segments_funded(&segments, 0, &mut join_res).unwrap();
    assert_eq!((none.dtype(), none.len()), (DType::F64, 0));
}

#[test]
fn top_positions_exclude_missing_rows_and_keep_ties_in_position_order() {
    let col = Column::i64_from_options([Some(2), None, Some(3), Some(2), None]);
    assert_eq!(col.top_positions(10, false).unwrap(), vec![2, 0, 3]);
    assert_eq!(col.top_positions(4, true).unwrap(), vec![0, 3, 2]);
    assert!(matches!(Column::str(vec!["a".into()]).top_positions(1, false), Err(VolasError::DType(_))));
}

#[test]
fn default_rank_keeps_missing_and_orders_large_integers_exactly() {
    let a = 1_i64 << 53;
    let col = Column::i64_from_options([Some(a + 1), None, Some(a), Some(a + 1)]);
    for (method, ascending, pct, expected) in [
        (crate::RankMethod::Average, true, false, [2.5_f64, f64::NAN, 1.0, 2.5]),
        (crate::RankMethod::Dense, false, true, [0.5, f64::NAN, 1.0, 0.5]),
    ] {
        let ranks = col.rank(method, ascending, pct).unwrap();
        for (&actual, expected) in ranks.as_f64().unwrap().iter().zip(expected) {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

#[test]
fn adopted_buffers_validate_storage_pairing_and_keep_the_allocation() {
    let i64_values = Buffer::from_vec(vec![7_i64, 9]);
    let ptr = i64_values.as_ptr();
    let ints = Column::from_i64_buffer(i64_values, na(2, &[1])).unwrap();
    let ColumnView::I64(values, validity) = ints.view() else { panic!("int64 view") };
    assert_eq!(values.as_ptr(), ptr);
    assert_eq!((values[0], validity.null_count()), (7, 1));
    let cases = [
        Column::from_i64_buffer(Buffer::from_vec(vec![1]), na(2, &[1])),
        Column::from_i32_buffer(Buffer::from_vec(vec![1]), na(2, &[1])),
        Column::from_bool_buffer(Buffer::from_vec(vec![true]), na(2, &[1])),
        Column::from_str_buffer(StrBuffer::from_vec(vec!["x".into()]), na(2, &[1])),
    ];
    for result in cases {
        assert_eq!(result.unwrap_err(), VolasError::Shape(
            "validity mask covers 2 values but the column has 1".into()
        ));
    }
    let views = [
        Column::from_f64_buffer(Buffer::from_vec(vec![1.0]), crate::Validity::dense()).unwrap(),
        Column::from_f32_buffer(Buffer::from_vec(vec![1.0]), crate::Validity::dense()).unwrap(),
        Column::from_i64_buffer(Buffer::from_vec(vec![1]), Validity::dense()).unwrap(),
        Column::from_i32_buffer(Buffer::from_vec(vec![1]), Validity::dense()).unwrap(),
        Column::from_bool_buffer(Buffer::from_vec(vec![true]), Validity::dense()).unwrap(),
        Column::from_str_buffer(StrBuffer::from_vec(vec!["x".into()]), Validity::dense()).unwrap(),
        Column::from_datetime_buffer(Buffer::from_vec(vec![1]), crate::Validity::dense()).unwrap(),
    ];
    for column in views {
        match column.view() {
            ColumnView::F64(v, _) => assert_eq!(v[0], 1.0),
            ColumnView::F32(v, _) => assert_eq!(v[0], 1.0),
            ColumnView::I64(v, mask) => assert_eq!((v[0], mask.null_count()), (1, 0)),
            ColumnView::I32(v, mask) => assert_eq!((v[0], mask.null_count()), (1, 0)),
            ColumnView::Bool(v, mask) => assert_eq!((v[0], mask.null_count()), (true, 0)),
            ColumnView::Str(v, mask) => assert_eq!((v.get(0), mask.null_count()), ("x", 0)),
            ColumnView::Datetime(v, _) => assert_eq!(v[0], 1),
        }
    }
}

#[test]
fn whole_column_append_consumes_the_owners_complete_extent() {
    let source = Column::i64_from_options([Some(2), None]);
    let mut target = Column::i64(vec![1]);
    let whole = source.whole();
    target.append_whole(whole);
    assert_eq!(target, Column::i64_from_options([Some(1), Some(2), None]));
}

#[test]
fn a_float64_export_reads_only_an_in_bounds_range_for_every_dtype() {
    // Every dtype refuses a row range past its end alike: a string column has no
    // float value to read, but its range is still the caller's contract.
    let columns = [
        Column::f64(vec![1.0, 2.0]),
        Column::f32(vec![1.0, 2.0]),
        Column::i64(vec![1, 2]),
        Column::i32(vec![1, 2]),
        Column::bool(vec![true, false]),
        Column::str(vec!["a".into(), "b".into()]),
        Column::datetime(vec![1, 2]).unwrap(),
    ];
    let budget = MemoryBudget::tracked();
    for col in &columns {
        assert_eq!(col.slice_in_budget(0, 2, &budget).unwrap().to_f64_vec().unwrap().len(), 2, "{}", col.dtype());
        #[allow(clippy::reversed_empty_ranges)]
        for range in [0..3, 2..3, 3..3, 2..1] {
            let read = col.slice_in_budget(range.start, range.end, &budget);
            assert!(matches!(read, Err(VolasError::Index(_))), "{} read {range:?} of 2 rows", col.dtype());
        }
    }
}

#[test]
fn a_float32_fill_is_stored_by_the_lossless_conversion() {
    // A float32 column takes a fill the way every other write narrows to float32:
    // rounded to float32 precision, but never a finite value turned to infinity.
    let col = nullable_f32([Some(1.0), None]);
    assert!(matches!(fill_numeric_cell(&col, 1e100), Err(VolasError::Overflow(_))));
    assert!(matches!(fill_numeric_cell(&col, -1e100), Err(VolasError::Overflow(_))));
    assert_eq!(fill_numeric_cell(&col, 0.1).unwrap(), Column::f32(vec![1.0, 0.1]));
    assert_eq!(fill_numeric_cell(&col, f64::INFINITY).unwrap(), Column::f32(vec![1.0, f32::INFINITY]));
}

#[test]
fn column_and_stats_kernels_refuse_fallible_alloc_and_tight_budget() {
    use crate::budget::{fail_next_alloc_vec, MemoryBudget};
    use crate::RankMethod;

    let f64_col = Column::f64(vec![1.0, 2.0, 3.0]);
    let i64_col = Column::i64(vec![1, 0, 2]);
    let i32_col = Column::i32(vec![1, 2, 3]);
    let bool_col = Column::bool(vec![true, false, true]);
    let str_col = Column::str(vec!["1".into(), "2".into(), "3".into()]);
    let null_f64 = Column::f64_with(
        vec![1.0, 0.0, 3.0],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    )
    .unwrap();

    // 1. stats.rs: cummax, cumprod, rank
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(f64_col.cummax(), Err(VolasError::Memory(_))), "stats cummax");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(f64_col.cumprod(), Err(VolasError::Memory(_))), "stats cumprod");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(f64_col.rank(RankMethod::Average, true, false), Err(VolasError::Memory(_))), "stats rank");
    }
    assert!(matches!(
        f64_col.unary_funded(UnaryOp::CumMax, &MemoryBudget::with_cap_and_quantum(8, 1)),
        Err(VolasError::Memory(_))
    ));

    // 2. column/export.rs: CollectF64 write & try_write
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(i32_col.to_f64_vec(), Err(VolasError::Memory(_))), "export write");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(i64_col.to_f64_vec(), Err(VolasError::Memory(_))), "export try_write");
    }

    // 3. column/replace.rs
    {
        let plan = i64_col.plan_replace(|i| i != 1, || Ok::<_, VolasError>(Column::i64(vec![9]))).unwrap().unwrap();
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(plan.run(), Err(VolasError::Memory(_))), "replace positions");
    }
    {
        let plan = i64_col.plan_replace(|i| i != 1, || Ok::<_, VolasError>(Column::i64(vec![9]))).unwrap().unwrap();
        assert!(matches!(plan.run_funded(&MemoryBudget::with_cap_and_quantum(8, 1)), Err(VolasError::Memory(_))));
    }

    // 4. column/kernels.rs: bool_running, shift_fill, clip_vec
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(bool_col.cummax(), Err(VolasError::Memory(_))), "kernels bool_running");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(f64_col.shift(1), Err(VolasError::Memory(_))), "kernels shift_fill");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(
            f64_col.clip(Some(ClipBound::Float(0.0)), Some(ClipBound::Float(2.0))),
            Err(VolasError::Memory(_))
        ), "kernels clip_vec");
    }

    // 5. column/pair.rs: map_rows
    {
        let cell = Column::f64(vec![2.0]);
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(
            f64_col.arith_funded(
                Operand::Cell { cell: &cell, reflected: false },
                ArithOp::Bin(BinOp::Add),
                &MemoryBudget::tracked(),
            ),
            Err(VolasError::Memory(_))
        ), "pair map_rows");
    }

    // 6. column/cast.rs
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(i64_col.cast(DType::Bool), Err(VolasError::Memory(_))), "cast i64->bool");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(str_col.cast(DType::F64), Err(VolasError::Memory(_))), "cast str->f64");
    }
    assert!(matches!(
        str_col.astype_funded(CastTarget::DType(DType::F64), &MemoryBudget::with_cap_and_quantum(8, 1)),
        Err(VolasError::Memory(_))
    ));

    // 7. column/ops.rs & build.rs
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(bool_col.unary(UnaryOp::Not), Err(VolasError::Memory(_))), "ops/build bool not");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(i32_col.unary(UnaryOp::Not), Err(VolasError::Memory(_))), "ops i32 not");
    }
    {
        let _g = fail_next_alloc_vec(0);
        let b = MemoryBudget::tracked();
        assert!(matches!(f64_col.compare_funded(Operand::Column(&f64_col), CmpOp::Lt, &b), Err(VolasError::Memory(_))), "ops compare_floats");
    }
    {
        let cell = Column::str(vec!["1".into()]);
        let _g = fail_next_alloc_vec(0);
        let b = MemoryBudget::tracked();
        assert!(matches!(str_col.compare_funded(Operand::Cell { cell: &cell, reflected: false }, CmpOp::Eq, &b), Err(VolasError::Memory(_))), "ops compare_str_scalar");
    }
    {
        let _g = fail_next_alloc_vec(0);
        let budget = crate::MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "join").unwrap();
        assert!(matches!(Column::join_segments_funded(&[(&i64_col, 0, i64_col.len()), (&i64_col, 0, i64_col.len())], 0, &mut res), Err(VolasError::Memory(_))), "lossless join");
    }

    // 8. column/transform.rs: neg, diff, fillna, ffill
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(f64_col.neg(), Err(VolasError::Memory(_))), "transform neg");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(f64_col.diff(1), Err(VolasError::Memory(_))), "transform diff");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(fill_numeric_cell(&null_f64, 0.0), Err(VolasError::Memory(_))), "transform fillna");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(null_f64.unary(UnaryOp::FillDir { forward: true }), Err(VolasError::Memory(_))), "transform ffill");
    }
    assert!(matches!(
        null_f64.unary_funded(UnaryOp::FillDir { forward: true }, &MemoryBudget::with_cap_and_quantum(8, 1)),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn isnan_isfinite_and_na_mask_use_fallible_alloc() {
    use crate::budget::{fail_next_alloc_vec, MemoryBudget};
    let col = Column::f64(vec![1.0, f64::NAN, f64::INFINITY]);
    let budget = MemoryBudget::tracked();
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(col.isnan_funded(&budget), Err(VolasError::Memory(_))), "isnan");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(matches!(col.isfinite_funded(&budget), Err(VolasError::Memory(_))), "isfinite");
    }
    {
        let _g = fail_next_alloc_vec(0);
        assert!(
            matches!(col.unary_funded(UnaryOp::NaMask { present: true }, &budget), Err(VolasError::Memory(_))),
            "na_mask"
        );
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
    .execute(&crate::MemoryBudget::tracked())
}
