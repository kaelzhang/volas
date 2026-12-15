//! The dtype-level rules a caller applies before reading a value ([`DType::check_cast`],
//! [`DType::check_epoch_cast`], [`DType::check_label`]) refuse exactly what their
//! value-level owners refuse by dtype, with the same error, for every pair of dtypes.

use super::*;
use crate::{Index, VolasError};

/// One cell of each dtype, chosen so that no value-level rule refuses it: `1` fits every
/// width, and the text both parses as a number and as an instant ("1").
fn sample(dtype: DType) -> Column {
    match dtype {
        DType::F64 => Column::f64(vec![1.0]),
        DType::F32 => Column::f32(vec![1.0]),
        DType::Bool => Column::bool(vec![true]),
        DType::I64 => Column::i64(vec![1]),
        DType::I32 => Column::i32(vec![1]),
        DType::Datetime => Column::datetime(vec![1]).unwrap(),
        DType::Utf8 => Column::str(vec!["1".into()]),
    }
}

/// The dtype error of `result`, if it is one (a value error is no dtype refusal).
fn dtype_error<T>(result: Result<T>) -> Option<String> {
    match result {
        Err(error @ VolasError::DType(_)) => Some(error.to_string()),
        _ => None,
    }
}

#[test]
fn check_cast_refuses_what_cast_refuses_by_dtype() {
    for from in DType::ALL {
        for to in DType::ALL {
            let rule = from.check_cast(to).err().map(|e| e.to_string());
            assert_eq!(rule, dtype_error(sample(from).cast(to)), "{from} -> {to}");
        }
        let parse = from.check_cast(DType::Datetime).err().map(|e| e.to_string());
        assert_eq!(parse, dtype_error(sample(from).to_datetime_in(&crate::tz::Tz::Utc)), "{from} parsed as datetime");
    }
    // one refusal of each kind, by its exact wording
    assert_eq!(
        DType::I64.check_cast(DType::Datetime).unwrap_err().to_string(),
        VolasError::DType("cannot parse a int64 column as datetime".into()).to_string()
    );
    assert!(DType::Utf8.check_cast(DType::Datetime).is_ok());
}

#[test]
fn check_epoch_cast_refuses_what_an_epoch_cast_refuses() {
    for from in DType::ALL {
        let rule = from.check_epoch_cast().err().map(|e| e.to_string());
        assert_eq!(rule, dtype_error(sample(from).epoch_to_datetime(crate::datetime::EpochUnit::Seconds)), "{from}");
    }
    // ingestion reads 32-bit numbers too, and names the wider set when it refuses
    assert!(sample(DType::I32).astype(crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors: crate::DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve }).is_ok());
    assert!(sample(DType::F32).astype(crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors: crate::DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve }).is_ok());
    assert_eq!(
        dtype_error(sample(DType::Bool).astype(crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors: crate::DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve })),
        Some(VolasError::DType(
            "cannot read a bool column as an epoch timestamp (need int32 / int64 / float32 / float64)".into()
        ).to_string())
    );
}

#[test]
fn check_label_refuses_what_an_index_refuses() {
    for dtype in DType::ALL {
        let rule = dtype.check_label().err().map(|e| e.to_string());
        assert_eq!(rule, dtype_error(Index::from_column(&sample(dtype))), "{dtype}");
    }
}
