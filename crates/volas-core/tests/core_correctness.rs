use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::datetime::{self, Rounding};
use volas_core::numeric::{exact_into, ExactConverted, ExactTarget, ExactValue};
use volas_core::{CastTarget, Column, DType, DataFrame, MemoryBudget, Validity, VolasError};

#[test]
fn cast_str_to_numeric_reports_overflow_and_invalid_cast_value() {
    let err_i32 = Column::str(vec!["3000000000".into()])
        .astype(CastTarget::DType(DType::I32))
        .unwrap_err();
    assert!(matches!(err_i32, VolasError::Overflow(_)), "got {err_i32:?}");

    let err_i64 = Column::str(vec!["99999999999999999999".into()])
        .astype(CastTarget::DType(DType::I64))
        .unwrap_err();
    assert!(matches!(err_i64, VolasError::Overflow(_)), "got {err_i64:?}");

    let err_f32 = Column::str(vec!["1e100".into()])
        .astype(CastTarget::DType(DType::F32))
        .unwrap_err();
    assert!(matches!(err_f32, VolasError::Overflow(_)), "got {err_f32:?}");

    let err_f64 = Column::str(vec!["1e400".into()])
        .astype(CastTarget::DType(DType::F64))
        .unwrap_err();
    assert!(matches!(err_f64, VolasError::Overflow(_)), "got {err_f64:?}");

    let err_bad = Column::str(vec!["abc".into()])
        .astype(CastTarget::DType(DType::I64))
        .unwrap_err();
    assert!(
        matches!(err_bad, VolasError::InvalidCastValue(_)),
        "got {err_bad:?}"
    );

    let err_frac = Column::str(vec!["1.5".into()])
        .astype(CastTarget::DType(DType::I32))
        .unwrap_err();
    assert!(
        matches!(err_frac, VolasError::InvalidCastValue(_)),
        "got {err_frac:?}"
    );
}

#[test]
fn selection_bool_runtime_value_failure_reports_invalid_cast_value() {
    let src = Column::bool(vec![true, false]);
    let cond = Column::bool(vec![true, false]);
    let mut budget = MemoryBudget::host_default();

    for rep in [
        Column::i64(vec![2]),
        Column::f64(vec![2.0]),
        Column::f64(vec![f64::NAN]),
        Column::f32(vec![f32::NAN]),
    ] {
        let err = Selection::new(
            &src,
            Keep::Condition {
                values: &cond,
                keep_on_true: true,
            },
            Replacement::Cell(&rep),
        )
        .and_then(|sel| sel.execute(&mut budget))
        .unwrap_err();
        assert!(
            matches!(err, VolasError::InvalidCastValue(_)),
            "expected InvalidCastValue, got {err:?}"
        );
    }
}

#[test]
fn cell_writes_data_row_after_rejects_out_of_bounds_and_usize_max() {
    let mut budget = MemoryBudget::host_default();
    let mut df_str = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["a".into(), "b".into(), "c".into()])],
        None,
    )
    .unwrap();
    let writes_str = df_str.check_writes(vec![], &mut budget).unwrap();
    let err_oob = writes_str.data_row_after(3).unwrap_err();
    assert!(matches!(err_oob, VolasError::Index(_)), "got {err_oob:?}");

    let mut df_i64 =
        DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2, 3])], None).unwrap();
    let writes_i64 = df_i64.check_writes(vec![], &mut budget).unwrap();
    let err_max = writes_i64.data_row_after(usize::MAX).unwrap_err();
    assert!(matches!(err_max, VolasError::Index(_)), "got {err_max:?}");
}

#[test]
fn cast_columns_rejects_out_of_bounds_position() {
    let df = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2])], None).unwrap();
    let err = df
        .cast_columns(&[(5, CastTarget::DType(DType::F64))], 0)
        .unwrap_err();
    assert!(matches!(err, VolasError::Index(_)), "got {err:?}");
}

#[test]
fn exact_into_float16_uses_ieee_round_to_nearest_even_threshold() {
    assert!(exact_into(ExactValue::Float(65_504.5), ExactTarget::Float16).is_ok());
    assert!(exact_into(ExactValue::Float(65_519.9), ExactTarget::Float16).is_ok());
    assert!(exact_into(ExactValue::Float(-65_519.9), ExactTarget::Float16).is_ok());
    assert!(matches!(
        exact_into(ExactValue::Float(65_520.0), ExactTarget::Float16),
        Err(VolasError::Overflow(_))
    ));
    assert!(matches!(
        exact_into(ExactValue::Float(-65_520.0), ExactTarget::Float16),
        Err(VolasError::Overflow(_))
    ));
}

#[test]
fn strptime_epoch_with_offset_overflow_reports_overflow() {
    let err = datetime::parse_ns_format("9223372036854775807 +0100", "%s %z").unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)), "got {err:?}");

    let err_neg = datetime::parse_ns_format("-9223372036854775808 -0100", "%s %z").unwrap_err();
    assert!(
        matches!(err_neg, VolasError::Overflow(_)),
        "got {err_neg:?}"
    );
}

#[test]
fn dt_round_rejects_non_positive_step_on_empty_and_all_na_columns() {
    let mut budget = MemoryBudget::host_default();
    let empty = Column::na_of(DType::Datetime, 0).unwrap();
    let err_empty = empty.dt_round(0, Rounding::Floor, &mut budget).unwrap_err();
    assert!(matches!(err_empty, VolasError::Value(_)), "got {err_empty:?}");

    let all_na = Column::na_of(DType::Datetime, 2).unwrap();
    let err_na = all_na.dt_round(-1, Rounding::Floor, &mut budget).unwrap_err();
    assert!(matches!(err_na, VolasError::Value(_)), "got {err_na:?}");

    // Non-datetime column still reports DType before step validation.
    let ints = Column::i64(vec![]);
    let err_dt = ints.dt_round(0, Rounding::Floor, &mut budget).unwrap_err();
    assert!(matches!(err_dt, VolasError::DType(_)), "got {err_dt:?}");
}

#[test]
fn exact_into_rejects_invalid_integer_bit_widths_without_panicking() {
    for target in [
        ExactTarget::Signed { bits: 0 },
        ExactTarget::Signed { bits: 128 },
        ExactTarget::Unsigned { bits: 0 },
        ExactTarget::Unsigned { bits: 65 },
    ] {
        assert!(matches!(
            exact_into(ExactValue::Int(0), target),
            Err(VolasError::UnsupportedDType(_))
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(0.0), target),
            Err(VolasError::UnsupportedDType(_))
        ));
        assert!(matches!(
            exact_into(ExactValue::Float(f64::NAN), target),
            Err(VolasError::UnsupportedDType(_))
        ));
    }
}

#[test]
fn exact_into_float_wide_preserves_64_bit_integer_precision() {
    let n = (1_i128 << 53) + 1;
    let out = exact_into(ExactValue::Int(n), ExactTarget::FloatWide).unwrap();
    assert_eq!(out, ExactConverted::Int(n));
}

#[test]
fn plan_replace_rejects_non_unit_replacement_column_without_panicking() {
    let col = Column::str(vec!["a".into()]);
    let planned = col
        .plan_replace(|_| true, || Ok::<_, VolasError>(Column::str(vec![])))
        .unwrap();
    let _ = planned.op();
    let err = planned.run().unwrap_err();
    assert!(matches!(err, VolasError::Shape(_)), "got {err:?}");

    let planned2 = col
        .plan_replace(
            |_| true,
            || Ok::<_, VolasError>(Column::str(vec!["x".into(), "y".into()])),
        )
        .unwrap();
    let err2 = planned2.run().unwrap_err();
    assert!(matches!(err2, VolasError::Shape(_)), "got {err2:?}");
}

#[test]
fn validity_slice_and_and_validate_bounds_and_lengths() {
    let v = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    assert!(matches!(v.slice(2, 1), Err(VolasError::Index(_))));
    assert!(matches!(v.slice(0, 4), Err(VolasError::Index(_))));

    let p = Validity::from_valid_iter(3, [false, true, true]).unwrap();
    assert!(matches!(p.slice(2, 1), Err(VolasError::Index(_))));
    assert!(matches!(p.slice(0, 4), Err(VolasError::Index(_))));

    let d = Validity::dense();
    assert!(matches!(d.slice(2, 1), Err(VolasError::Index(_))));

    let a = Validity::from_valid_iter(2, [true, false]).unwrap();
    let b = Validity::from_valid_iter(5, [false, true, true, true, true]).unwrap();
    assert!(matches!(a.and(&b), Err(VolasError::Shape(_))));
    assert!(matches!(b.and(&a), Err(VolasError::Shape(_))));
    assert!(matches!(v.take(&[3]), Err(VolasError::Index(_))));
    assert!(matches!(p.take(&[3]), Err(VolasError::Index(_))));
}
