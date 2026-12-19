//! Small history segments isolate lossless promotions and inserted holes.
use volas_core::{Column, DType, MemoryBudget, Validity};

#[test]
fn f64_history_promotes_nullable_narrow_columns_losslessly() {
    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("joined column bytes");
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
        let output = narrow.join_lossless_in(&float, &mut workspace, 0).unwrap();
        let data = output.as_f64().unwrap();
        assert_eq!(data[0], present);
        assert!(!output.is_valid(1));
        assert_eq!(data[2], 0.5);
    }
    let output = Column::f32(vec![0.25]).join_lossless_in(&float, &mut workspace, 0).unwrap();
    drop(workspace);
    scope.commit();
    assert_eq!(output.as_f64().unwrap(), &[0.25, 0.5]);
}

#[test]
fn integer_history_promotes_bool_and_preserves_its_hole() {
    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("joined column bytes");
    let flags = Column::bool_from_options([Some(true), None]);
    let wide = flags
        .clone()
        .join_lossless_in(&Column::i64(vec![1i64 << 54]), &mut workspace, 0)
        .unwrap();
    assert!(wide.equals(&Column::i64_from_options([Some(1), None, Some(1i64 << 54)])));
    let narrow = flags.join_lossless_in(&Column::i32(vec![-3]), &mut workspace, 0).unwrap();
    drop(workspace);
    scope.commit();
    assert_eq!(narrow.dtype(), DType::I32);
    assert_eq!((narrow.get_f64(0), narrow.get_f64(2)), (1.0, -3.0));
    assert!(!narrow.is_valid(1));
}

#[test]
fn a_dense_f32_join_preserves_the_known_dense_fact() {
    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("joined column bytes");
    let left = Column::f32(vec![0.25]);
    let right = Column::f32(vec![-0.5]);
    assert!(!left.has_nan() && !right.has_nan());
    let out = left.join_lossless_in(&right, &mut workspace, 0).unwrap();
    drop(workspace);
    scope.commit();
    assert_eq!(out.known_has_nan(), Some(false));
    assert!(out.equals(&Column::f32(vec![0.25, -0.5])));
}

#[test]
fn i32_history_widens_to_i64_without_rounding_the_wide_value() {
    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("joined column bytes");
    let wide = (1i64 << 54) + 1;
    let out = Column::i32(vec![-7])
        .join_lossless_in(&Column::i64(vec![wide]), &mut workspace, 0)
        .unwrap();
    drop(workspace);
    scope.commit();
    assert_eq!(out.as_i64().unwrap(), &[-7, wide]);
}
