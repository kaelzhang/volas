use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::datetime::Rounding;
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
fn boolean_selection_rejects_non_boolean_numeric_replacements() {
    let src = Column::bool(vec![true, false]);
    let cond = Column::bool(vec![true, false]);
    let budget = MemoryBudget::tracked();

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
        .and_then(|sel| sel.execute(&budget))
        .unwrap_err();
        assert!(
            matches!(err, VolasError::DType(_)),
            "expected DType, got {err:?}"
        );
    }

    let valid = Column::bool(vec![true]);
    let replaced = Selection::new(
        &src,
        Keep::Condition { values: &cond, keep_on_true: true },
        Replacement::Cell(&valid),
    ).and_then(|selection| selection.execute(&budget)).unwrap();
    assert_eq!(replaced, Column::bool(vec![true, true]));
}

#[test]
fn frame_row_selection_rejects_out_of_bounds_and_usize_max() {
    let budget = MemoryBudget::tracked();
    let df_str = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["a".into(), "b".into(), "c".into()])],
        None,
    )
    .unwrap();
    let err_oob = df_str.slice_rows_funded(3, 4, volas_core::SliceMode::ReadOnly, &budget).unwrap_err();
    assert!(matches!(err_oob, VolasError::Index(_)), "got {err_oob:?}");

    let df_i64 =
        DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2, 3])], None).unwrap();
    let err_max = df_i64.slice_rows_funded(usize::MAX, usize::MAX, volas_core::SliceMode::ReadOnly, &budget).unwrap_err();
    assert!(matches!(err_max, VolasError::Index(_)), "got {err_max:?}");
}

#[test]
fn cast_columns_rejects_out_of_bounds_position() {
    let df = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2])], None).unwrap();
    let budget = volas_core::MemoryBudget::tracked();
    let err = df
        .cast_columns_funded(&[(5, CastTarget::DType(DType::F64))], &budget)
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
    let err = explicit_utc("9223372036854775807 +0100", "%s %z").unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)), "got {err:?}");

    let err_neg = explicit_utc("-9223372036854775808 -0100", "%s %z").unwrap_err();
    assert!(
        matches!(err_neg, VolasError::Overflow(_)),
        "got {err_neg:?}"
    );
}

#[test]
fn dt_round_rejects_non_positive_step_on_empty_and_all_na_columns() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "na_of").unwrap();
    let empty = Column::na_of_funded(DType::Datetime, 0, &mut res).unwrap();
    let err_empty = empty
        .dt_round_funded(Rounding::Floor, 0, &volas_core::Tz::DATETIME_COLUMN, &budget)
        .unwrap_err();
    assert!(matches!(err_empty, VolasError::Value(_)), "got {err_empty:?}");

    let all_na = Column::na_of_funded(DType::Datetime, 2, &mut res).unwrap();
    let err_na = all_na
        .dt_round_funded(Rounding::Floor, -1, &volas_core::Tz::DATETIME_COLUMN, &budget)
        .unwrap_err();
    assert!(matches!(err_na, VolasError::Value(_)), "got {err_na:?}");

    // Non-datetime column still reports DType before step validation.
    let ints = Column::i64(vec![]);
    let err_dt = ints
        .dt_round_funded(Rounding::Floor, 0, &volas_core::Tz::DATETIME_COLUMN, &budget)
        .unwrap_err();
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
    let err = col
        .plan_replace(|_| true, || Ok::<_, VolasError>(Column::str(vec![])))
        .err()
        .expect("empty replacement cell must fail at plan_replace");
    assert!(matches!(err, VolasError::Shape(_)), "got {err:?}");

    let err2 = col
        .plan_replace(
            |_| true,
            || Ok::<_, VolasError>(Column::str(vec!["x".into(), "y".into()])),
        )
        .err()
        .expect("multi-row replacement cell must fail at plan_replace");
    assert!(matches!(err2, VolasError::Shape(_)), "got {err2:?}");
}

#[test]
fn validity_slice_and_and_validate_bounds_and_lengths() {
    let budget = MemoryBudget::tracked();
    let v = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    let v_col = Column::i64_with(vec![1, 2, 3], v.clone()).unwrap();
    assert!(matches!(v_col.slice_in_ar7_budget(2, 1, &budget), Err(VolasError::Index(_))));
    assert!(matches!(v_col.slice_in_ar7_budget(0, 4, &budget), Err(VolasError::Index(_))));

    let p = Validity::from_valid_iter(3, [false, true, true]).unwrap();
    let p_col = Column::i64_with(vec![1, 2, 3], p.clone()).unwrap();
    assert!(matches!(p_col.slice_in_ar7_budget(2, 1, &budget), Err(VolasError::Index(_))));
    assert!(matches!(p_col.slice_in_ar7_budget(0, 4, &budget), Err(VolasError::Index(_))));

    let d_col = Column::i64(vec![1, 2, 3]);
    assert!(matches!(d_col.slice_in_ar7_budget(2, 1, &budget), Err(VolasError::Index(_))));

    let a = Validity::from_valid_iter(2, [true, false]).unwrap();
    let b = Validity::from_valid_iter(5, [false, true, true, true, true]).unwrap();
    assert!(matches!(a.and(&b), Err(VolasError::Shape(_))));
    assert!(matches!(b.and(&a), Err(VolasError::Shape(_))));
    assert!(matches!(v.take(&[3]), Err(VolasError::Index(_))));
    assert!(matches!(p.take(&[3]), Err(VolasError::Index(_))));
}

#[test]
fn integer_sum_and_prod_accumulate_widely_and_check_only_final_result() {
    use volas_core::{MemoryBudget, Reduction, ReductionOptions, Scalar};
    let budget = MemoryBudget::tracked();
    let opts = ReductionOptions::default();

    let col = Column::i64(vec![i64::MAX, 1, -1]);
    assert_eq!(
        col.reduce_funded(Reduction::Sum, opts, &budget).unwrap(),
        Scalar::I64(i64::MAX)
    );
    let col_min = Column::i64(vec![i64::MIN, -1, 1]);
    assert_eq!(
        col_min.reduce_funded(Reduction::Sum, opts, &budget).unwrap(),
        Scalar::I64(i64::MIN)
    );
    let col_over = Column::i64(vec![i64::MAX, 1]);
    assert!(matches!(
        col_over.reduce_funded(Reduction::Sum, opts, &budget),
        Err(VolasError::Overflow(_))
    ));

    let prod_flip = Column::i64(vec![i64::MIN, -1, -1]);
    assert_eq!(
        prod_flip.reduce_funded(Reduction::Prod, opts, &budget).unwrap(),
        Scalar::I64(i64::MIN)
    );
    let prod_zero = Column::i64(vec![i64::MAX, 2, 0]);
    assert_eq!(
        prod_zero.reduce_funded(Reduction::Prod, opts, &budget).unwrap(),
        Scalar::I64(0)
    );
    let prod_over = Column::i64(vec![i64::MAX, 2]);
    assert!(matches!(
        prod_over.reduce_funded(Reduction::Prod, opts, &budget),
        Err(VolasError::Overflow(_))
    ));
}

#[test]
fn float32_unary_reductions_return_float32_in_core() {
    use volas_core::{reduce_scalars, MemoryBudget, QuantileMethod, Reduction, ReductionOptions, Scalar};
    let budget = MemoryBudget::tracked();
    let opts = ReductionOptions::default();
    let col = Column::f32(vec![1.0, 2.0, 3.0, 4.0]);
    for op in [
        Reduction::Sum,
        Reduction::Prod,
        Reduction::Min,
        Reduction::Max,
        Reduction::Mean,
        Reduction::Var { ddof: 1 },
        Reduction::Std { ddof: 1 },
        Reduction::Sem { ddof: 1 },
        Reduction::Skew,
        Reduction::Kurt,
        Reduction::Median,
        Reduction::Quantile { q: 0.5, interpolation: QuantileMethod::Linear },
    ] {
        let val = col.reduce_funded(op, opts, &budget).unwrap();
        assert_eq!(val.dtype(), DType::F32, "Column::reduce_funded({op:?}) on F32 must return F32, got {val:?}");
    }
    let scalars = [Scalar::F32(1.0), Scalar::F32(2.0), Scalar::F32(3.0)];
    let mean = reduce_scalars(&scalars, Reduction::Mean, opts, &budget).unwrap();
    assert_eq!(mean, Scalar::F32(2.0));
}

#[test]
fn datetime_text_sub_nanosecond_precision_loss_is_uniform_across_all_entries() {
    use volas_core::{datetime, CastTarget, DatetimeParseErrors, FloatNaNMode, Tz};
    let expected = datetime::parse_ns("2024-01-07 00:00:00.123456789").unwrap();

    // 1. Auto-infer
    assert!(matches!(
        datetime::parse_ns("2024-01-07 00:00:00.1234567891"),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert_eq!(
        datetime::parse_ns("2024-01-07 00:00:00.123456789000").unwrap(),
        expected
    );
    assert!(matches!(
        datetime::parse_ns("2024-01-07T00:00:00.1234567891Z"),
        Err(VolasError::PrecisionLoss(_))
    ));

    // 2. Explicit formats: %+, %.f, %f
    for (lossy, exact, fmt) in [
        ("2024-01-07T00:00:00.1234567891Z", "2024-01-07T00:00:00.123456789000Z", "%+"),
        ("2024-01-07 00.1234567891", "2024-01-07 00.123456789000", "%F %S%.f"),
        ("2024-01-07 00 1234567891", "2024-01-07 00 123456789000", "%F %S %f"),
    ] {
        assert!(
            matches!(explicit_utc(lossy, fmt), Err(VolasError::PrecisionLoss(_))),
            "lossy {lossy} with {fmt} must raise PrecisionLoss"
        );
        assert_eq!(
            explicit_utc(exact, fmt).unwrap(),
            expected,
            "trailing zeros {exact} with {fmt} must be accepted"
        );
    }

    // 3. Epoch text
    for (lossy, exact, unit, want) in [
        ("1.0000000001", "1.000000000000", "s", 1_000_000_000i64),
        ("1.0000001", "1.000000000", "ms", 1_000_000i64),
        ("1.0001", "1.000000", "us", 1_000i64),
        ("1.5", "1.000", "ns", 1i64),
        ("1e-10", "0e-10", "s", 0i64),
    ] {
        assert!(
            matches!(datetime::epoch_text_to_ns(lossy, datetime::EpochUnit::parse(unit).unwrap()), Err(VolasError::PrecisionLoss(_))),
            "epoch {lossy} ({unit}) must raise PrecisionLoss"
        );
        assert_eq!(
            datetime::epoch_text_to_ns(exact, datetime::EpochUnit::parse(unit).unwrap()).unwrap(),
            want,
            "epoch {exact} ({unit}) trailing zeros must be accepted"
        );
    }

    // 4. errors='coerce' converts PrecisionLoss to NA
    let col = Column::str(vec![
        "2024-01-07 00:00:00.1234567891".into(),
        "2024-01-07 00:00:00.123456789000".into(),
    ]);
    let target = CastTarget::Ingest {
        unit: volas_core::datetime::EpochUnit::Nanoseconds,
        format: None,
        tz: &Tz::Utc,
        errors: DatetimeParseErrors::Coerce,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let coerced = col.astype(target).unwrap();
    assert!(!coerced.is_valid(0));
    assert!(coerced.is_valid(1));
    assert_eq!(coerced.as_datetime().unwrap()[1], expected);
}

#[test]
fn scalar_fits_dtype_reports_exact_lossless_fit() {
    use volas_core::Scalar;
    assert!(Scalar::NA(DType::F64).fits_dtype(DType::Utf8));
    assert!(Scalar::Bool(true).fits_dtype(DType::Bool));
    assert!(!Scalar::Bool(true).fits_dtype(DType::I64));
    assert!(Scalar::I32(1 << 24).fits_dtype(DType::F32));
    assert!(!Scalar::I32((1 << 24) + 1).fits_dtype(DType::F32));
    assert!(Scalar::I64(1 << 53).fits_dtype(DType::F64));
    assert!(!Scalar::I64((1 << 53) + 1).fits_dtype(DType::F64));
    assert!(Scalar::I64(i64::from(i32::MAX)).fits_dtype(DType::I32));
    assert!(!Scalar::I64(i64::from(i32::MAX) + 1).fits_dtype(DType::I32));
    assert!(Scalar::F64(1.5).fits_dtype(DType::F32));
    assert!(Scalar::F64(f64::NAN).fits_dtype(DType::F32));
    assert!(!Scalar::F64(0.1).fits_dtype(DType::F32));
    assert!(!Scalar::F64(1.0).fits_dtype(DType::I64));
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "explicit utc").unwrap();
    Ok(volas_core::datetime::Strptime::new_funded(format, &mut res)?
        .parse_funded(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res)?
        .expect("strict explicit parse yields an instant"))
}
