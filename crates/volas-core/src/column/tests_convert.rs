//! The lossless conversion owner and the int64 <-> float exactness
//! predicates it is built on.

use super::*;
use crate::numeric::{
    cmp_i64_f64, exact_into, i64_to_f64_exact, in_f64_domain, outside_f64_domain, ExactTarget,
    ExactValue,
};
use std::cmp::Ordering::{Equal, Greater, Less};

const B: i64 = (1 << 53) + 1;

fn dtype_err<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(VolasError::DType(_)))
}

fn overflow_err<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(VolasError::Overflow(_)))
}

fn precision_err<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(VolasError::PrecisionLoss(_)))
}

fn invalid_cast_err<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(VolasError::InvalidCastValue(_)))
}

#[test]
fn narrow_float_and_integer_columns_keep_their_input_band_after_widening() {
    use crate::missing::InputFact;

    let smallest = Column::f32(vec![f32::from_bits(1), -0.0, f32::MAX]);
    assert_eq!(smallest.input_fact_with_floor(), InputFact::WithinBand);
    assert_eq!(Column::i64(vec![0, 1, -1]).input_fact_with_floor(), InputFact::WithinBand);
    let missing = Column::f32(vec![0.0, f32::NEG_INFINITY]);
    assert_eq!(missing.input_fact_with_floor(), InputFact::NonFinite);
}

#[test]
fn exactness_predicates() {
    assert_eq!(i64_to_f64_exact(1 << 60), Some((1u64 << 60) as f64));
    assert_eq!(i64_to_f64_exact(B), None);
    assert_eq!(i64_to_f64_exact(i64::MAX), None); // rounds to 2^63, not an i64
    assert_eq!(i64_to_f64_exact(i64::MIN), Some(-9.223_372_036_854_776e18));
    assert!(precision_err(exact_into(ExactValue::Int((1 << 24) + 1), ExactTarget::F32)));
    assert!(precision_err(exact_into(ExactValue::Int(i64::MAX.into()), ExactTarget::F32)));
    assert_eq!(
        exact_into(ExactValue::Int(1 << 24), ExactTarget::F32).unwrap().as_f32(),
        16_777_216.0
    );
    assert!(in_f64_domain(1 << 53) && in_f64_domain(-(1 << 53)) && !in_f64_domain(B));
    assert!(matches!(outside_f64_domain(B, "var"), VolasError::PrecisionLoss(m) if m.starts_with("var")));
    assert_eq!(exact_into(ExactValue::Float(0.1), ExactTarget::F32).unwrap().as_f32(), 0.1_f32);
    assert!(overflow_err(exact_into(ExactValue::Float(1e300), ExactTarget::F32)));
    assert_eq!(
        exact_into(ExactValue::Float(f64::INFINITY), ExactTarget::F32).unwrap().as_f32(),
        f32::INFINITY
    );
    assert!(exact_into(ExactValue::Float(f64::NAN), ExactTarget::F32).unwrap().as_f32().is_nan());
}

#[test]
fn exact_int_float_ordering() {
    assert_eq!(cmp_i64_f64(B, (1u64 << 53) as f64), Some(Greater));
    assert_eq!(cmp_i64_f64(1 << 53, (1u64 << 53) as f64), Some(Equal));
    assert_eq!(cmp_i64_f64(2, 2.5), Some(Less));
    assert_eq!(cmp_i64_f64(-2, -2.5), Some(Greater));
    assert_eq!(cmp_i64_f64(i64::MAX, 9.223_372_036_854_776e18), Some(Less));
    assert_eq!(cmp_i64_f64(i64::MIN, -9.3e18), Some(Greater));
    assert_eq!(cmp_i64_f64(0, f64::INFINITY), Some(Less));
    assert_eq!(cmp_i64_f64(0, f64::NAN), None);
}

#[test]
fn convert_lossless_to_floats() {
    use DType::{F32, F64};
    let b = MemoryBudget::tracked();
    let ints = Column::i64_masked(vec![1, 0], Validity::from_valid_iter(2, [true, false]).unwrap());
    let f = ints.convert_lossless_funded(F64, &b).unwrap();
    assert!(f.equals(&nullable_f64([Some(1.0), None])));
    assert!(precision_err(Column::i64(vec![B]).convert_lossless_funded(F64, &b)));
    assert!(precision_err(Column::i64(vec![(1 << 24) + 1]).convert_lossless_funded(F32, &b)));
    assert!(Column::bool(vec![true]).convert_lossless_funded(F32, &b).unwrap().equals(&Column::f32(vec![1.0])));
    // float64 -> float32 rounds precision but never overflows to inf
    assert!(overflow_err(Column::f64(vec![1e300]).convert_lossless_funded(F32, &b)));
    assert!(Column::f64(vec![f64::NAN]).convert_lossless_funded(F32, &b).unwrap().equals(&Column::f32(vec![f32::NAN])));
    assert_eq!(Column::f32(vec![0.5]).convert_lossless_funded(F64, &b).unwrap(), Column::f64(vec![0.5]));
    // same dtype: shared as-is
    assert_eq!(Column::f64(vec![2.0]).convert_lossless_funded(F64, &b).unwrap(), Column::f64(vec![2.0]));
}

#[test]
fn convert_lossless_to_ints() {
    use DType::{I32, I64};
    let b = MemoryBudget::tracked();
    let f = nullable_f64([Some(2.0), None]);
    assert!(invalid_cast_err(Column::f64(vec![f64::NAN]).convert_lossless_funded(I64, &b)));
    let i = f.convert_lossless_funded(I64, &b).unwrap();
    assert_eq!(i.as_i64().unwrap()[0], 2);
    assert!(!i.is_valid(1));
    assert!(precision_err(Column::f64(vec![2.5]).convert_lossless_funded(I64, &b)));
    assert!(overflow_err(Column::f64(vec![1e20]).convert_lossless_funded(I64, &b)));
    assert!(overflow_err(Column::i64(vec![1 << 40]).convert_lossless_funded(I32, &b)));
    assert!(overflow_err(Column::f32(vec![3e9]).convert_lossless_funded(I32, &b)));
    assert_eq!(Column::i64(vec![7]).convert_lossless_funded(I32, &b).unwrap(), Column::i32(vec![7]));
    assert_eq!(Column::bool(vec![true]).convert_lossless_funded(I64, &b).unwrap(), Column::i64(vec![1]));
}

#[test]
fn convert_lossless_rejects_other_kinds() {
    let b = MemoryBudget::tracked();
    assert!(dtype_err(Column::str(vec!["1".into()]).convert_lossless_funded(DType::F64, &b)));
    assert!(dtype_err(Column::i64(vec![1]).convert_lossless_funded(DType::Bool, &b)));
    assert!(dtype_err(Column::datetime(vec![1]).unwrap().convert_lossless_funded(DType::I32, &b)));
    assert!(dtype_err(Column::f64(vec![1.0]).convert_lossless_funded(DType::Utf8, &b)));
}

#[test]
fn astype_never_saturates() {
    assert!(overflow_err(Column::f64(vec![1e20]).cast(DType::I64)));
    assert!(overflow_err(Column::f32(vec![-1e30]).cast(DType::I64)));
    assert!(precision_err(Column::f64(vec![-2.7]).cast(DType::I64)));
    assert_eq!(Column::f64(vec![-2.0]).cast(DType::I64).unwrap(), Column::i64(vec![-2]));
    assert!(precision_err(Column::i64(vec![B]).cast(DType::F64)));
    assert!(overflow_err(Column::f64(vec![1e300]).cast(DType::F32)));
    // a float epoch past int64 is unconvertible, not saturated to i64::MAX
    assert!(Column::f64(vec![1e30]).epoch_to_datetime(crate::datetime::EpochUnit::Nanoseconds).is_err());
    let ingest = CastTarget::Ingest {
        unit: crate::datetime::EpochUnit::Nanoseconds, format: None, tz: &crate::Tz::Utc,
        errors: DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve,
    };
    assert!(overflow_err(Column::f64(vec![9.3e18]).astype(ingest)));
}

#[test]
fn convert_lossless_infinities_to_ints_raise_overflow() {
    use DType::{I32, I64};
    let b = MemoryBudget::tracked();
    assert!(matches!(
        Column::f64(vec![f64::INFINITY]).convert_lossless_funded(I64, &b),
        Err(VolasError::Overflow(ref msg)) if msg == "inf is out of the int64 range"
    ));
    assert!(matches!(
        Column::f64(vec![f64::NEG_INFINITY]).convert_lossless_funded(I64, &b),
        Err(VolasError::Overflow(ref msg)) if msg == "-inf is out of the int64 range"
    ));
    assert!(matches!(
        Column::f64(vec![f64::INFINITY]).convert_lossless_funded(I32, &b),
        Err(VolasError::Overflow(ref msg)) if msg == "inf is out of the int32 range"
    ));
    assert!(matches!(
        Column::f32(vec![f32::NEG_INFINITY]).convert_lossless_funded(I32, &b),
        Err(VolasError::Overflow(ref msg)) if msg == "-inf is out of the int32 range"
    ));
}

#[test]
fn convert_lossless_and_assignable_enforce_caller_budget() {
    let source = Column::i64(vec![1; 1024]);
    let target = Column::f64(vec![0.0; 1024]);
    let tiny = MemoryBudget::with_cap_and_quantum(128, 1);
    let err = source
        .convert_lossless_funded(DType::F64, &tiny)
        .expect_err("convert_lossless must refuse output past caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert_eq!(tiny.report().reserved_bytes, 0, "refused conversion must not charge budget");

    let tiny = MemoryBudget::with_cap_and_quantum(128, 1);
    let err = source
        .convert_lossless_funded(target.dtype(), &tiny)
        .expect_err("assignable must refuse conversion past caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert_eq!(tiny.report().reserved_bytes, 0, "refused assignable conversion must not charge budget");
}

#[test]
fn convert_lossless_and_plan_append_roll_back_budget_on_error() {
    let budget = MemoryBudget::with_cap_and_quantum(64 * 1024, 1);
    let err = Column::f64(vec![1.5; 256])
        .convert_lossless_funded(DType::I64, &budget)
        .unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "expected PrecisionLoss, got {err}");
    assert_eq!(budget.report().reserved_bytes, 0, "failed convert_lossless must roll back budget");

    let mut target_i64 = crate::DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![1])],
        Some(crate::Index::new(None, crate::IndexKind::Datetime(vec![100].into(), crate::Tz::Utc)).unwrap()),
    ).unwrap();
    let bad_cast = crate::DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.5; 128])],
        Some(crate::Index::new(
            None,
            crate::IndexKind::Datetime((200..328).collect::<Vec<_>>().into(), crate::Tz::Utc),
        ).unwrap()),
    ).unwrap();
    let err = target_i64.append_in_window_funded(&bad_cast, 0, 0, &budget).expect_err("cast must fail");
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "expected PrecisionLoss, got {err}");
    assert_eq!(budget.report().reserved_bytes, 0, "failed admit_rows cast must roll back budget");

    let mut target_f64 = crate::DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0, 2.0])],
        Some(crate::Index::new(None, crate::IndexKind::Datetime(vec![100, 200].into(), crate::Tz::Utc)).unwrap()),
    ).unwrap();
    let out_of_order = crate::DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![3; 128])],
        Some(crate::Index::new(
            None,
            crate::IndexKind::Datetime((1..129).collect::<Vec<_>>().into(), crate::Tz::Utc),
        ).unwrap()),
    ).unwrap();
    let err = target_f64.append_in_window_funded(&out_of_order, 0, 0, &budget).expect_err("row_plan must fail");
    assert!(matches!(err, VolasError::Value(_)), "expected Value, got {err}");
    assert_eq!(budget.report().reserved_bytes, 0, "failed row_plan must roll back admit_rows budget");
}
