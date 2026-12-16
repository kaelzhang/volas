use volas_core::{Column, MemoryBudget, Reduction, ReductionOptions, Scalar, VolasError};

fn nan() -> f64 {
    f64::NAN
}

fn reduce_dense(col: &Column, op: Reduction) -> volas_core::Result<Scalar> {
    col.reduce(
        op,
        None,
        ReductionOptions {
            skipna: false,
            min_count: 0,
            ..ReductionOptions::default()
        },
        &mut MemoryBudget::host_default(),
    )
}

#[test]
fn dense_reductions_propagate_nan_and_preserve_dtype() {
    // A participating NaN propagates. An empty slice gives the identity.
    assert!(matches!(
        reduce_dense(&Column::f64(vec![1.0, nan(), 2.0, 3.0]), Reduction::Prod).unwrap(),
        Scalar::F64(v) if v.is_nan()
    ));
    assert!(matches!(
        reduce_dense(&Column::f64(vec![nan(), nan()]), Reduction::Prod).unwrap(),
        Scalar::F64(v) if v.is_nan()
    ));
    assert_eq!(
        reduce_dense(&Column::f64(vec![]), Reduction::Prod).unwrap(),
        Scalar::F64(1.0)
    );
    assert!(matches!(
        reduce_dense(&Column::f64(vec![1.0, nan(), 2.0, 3.0]), Reduction::Sum).unwrap(),
        Scalar::F64(v) if v.is_nan()
    ));
    assert_eq!(
        reduce_dense(&Column::f64(vec![]), Reduction::Sum).unwrap(),
        Scalar::F64(0.0)
    );

    // int: native i64, checked (an overflow is an error, never a wrap)
    assert_eq!(
        reduce_dense(&Column::i64(vec![1, 2, 3]), Reduction::Sum).unwrap(),
        Scalar::I64(6)
    );
    assert_eq!(
        reduce_dense(&Column::i64(vec![2, 3, 4]), Reduction::Prod).unwrap(),
        Scalar::I64(24)
    );
    assert!(matches!(
        reduce_dense(&Column::i64(vec![i64::MAX, 1]), Reduction::Sum),
        Err(VolasError::Overflow(_))
    ));
    assert!(matches!(
        reduce_dense(&Column::i64(vec![i64::MAX, 2]), Reduction::Prod),
        Err(VolasError::Overflow(_))
    ));

    // An extreme propagates NaN and returns NA for an empty slice.
    assert!(matches!(
        reduce_dense(&Column::f64(vec![3.0, nan(), 1.0, 2.0]), Reduction::Min).unwrap(),
        Scalar::F64(v) if v.is_nan()
    ));
    assert!(matches!(
        reduce_dense(&Column::f64(vec![3.0, nan(), 1.0, 2.0]), Reduction::Max).unwrap(),
        Scalar::F64(v) if v.is_nan()
    ));
    assert_eq!(
        reduce_dense(&Column::i64(vec![1, 5, 2]), Reduction::Max).unwrap(),
        Scalar::I64(5)
    );
    assert_eq!(
        reduce_dense(&Column::f64(vec![]), Reduction::Min).unwrap(),
        Scalar::NA(volas_core::DType::F64)
    );
    assert!(matches!(
        reduce_dense(&Column::f64(vec![nan(), nan()]), Reduction::Max).unwrap(),
        Scalar::F64(v) if v.is_nan()
    ));
}
