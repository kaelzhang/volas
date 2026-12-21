//! Small history segments isolate lossless promotions and inserted holes.
use volas_core::{Column, DType, MemoryBudget, Validity};

#[test]
fn f64_history_promotes_nullable_narrow_columns_losslessly() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "joined column bytes").unwrap();
    let float = Column::f64(vec![0.5]);
    for (narrow, present) in [
        (
            Column::i32_with(
                vec![-7, 0],
                Validity::from_valid_iter(2, [true, false]).unwrap(),
            )
            .unwrap(),
            -7.0,
        ),
        (Column::bool_from_options([Some(true), None]), 1.0),
    ] {
        let output = Column::join_segments_funded(
            &[(&narrow, 0, narrow.len()), (&float, 0, float.len())],
            0,
            &mut res,
        )
        .unwrap();
        let data = output.as_f64().unwrap();
        assert_eq!(data[0], present);
        assert!(!output.is_valid(1));
        assert_eq!(data[2], 0.5);
    }
    let left = Column::f32(vec![0.25]);
    let output = Column::join_segments_funded(
        &[(&left, 0, left.len()), (&float, 0, float.len())],
        0,
        &mut res,
    )
    .unwrap();
    drop(res);
    assert_eq!(output.as_f64().unwrap(), &[0.25, 0.5]);
}

#[test]
fn integer_history_promotes_bool_and_preserves_its_hole() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "joined column bytes").unwrap();
    let flags = Column::bool_from_options([Some(true), None]);
    let wide_rhs = Column::i64(vec![1i64 << 54]);
    let wide = Column::join_segments_funded(
        &[(&flags, 0, flags.len()), (&wide_rhs, 0, wide_rhs.len())],
        0,
        &mut res,
    )
    .unwrap();
    assert!(wide.equals(&Column::i64_from_options([Some(1), None, Some(1i64 << 54)])));
    let narrow_rhs = Column::i32(vec![-3]);
    let narrow = Column::join_segments_funded(
        &[(&flags, 0, flags.len()), (&narrow_rhs, 0, narrow_rhs.len())],
        0,
        &mut res,
    )
    .unwrap();
    drop(res);
    assert_eq!(narrow.dtype(), DType::I32);
    assert_eq!((narrow.get_f64(0), narrow.get_f64(2)), (1.0, -3.0));
    assert!(!narrow.is_valid(1));
}

#[test]
fn a_dense_f32_join_preserves_the_known_dense_fact() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "joined column bytes").unwrap();
    let left = Column::f32(vec![0.25]);
    let right = Column::f32(vec![-0.5]);
    assert!(!left.has_nan() && !right.has_nan());
    let out = Column::join_segments_funded(
        &[(&left, 0, left.len()), (&right, 0, right.len())],
        0,
        &mut res,
    )
    .unwrap();
    drop(res);
    assert_eq!(out.known_has_nan(), Some(false));
    assert!(out.equals(&Column::f32(vec![0.25, -0.5])));
}

#[test]
fn i32_history_widens_to_i64_without_rounding_the_wide_value() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "joined column bytes").unwrap();
    let wide = (1i64 << 54) + 1;
    let lhs = Column::i32(vec![-7]);
    let rhs = Column::i64(vec![wide]);
    let out = Column::join_segments_funded(
        &[(&lhs, 0, lhs.len()), (&rhs, 0, rhs.len())],
        0,
        &mut res,
    )
    .unwrap();
    drop(res);
    assert_eq!(out.as_i64().unwrap(), &[-7, wide]);
}
