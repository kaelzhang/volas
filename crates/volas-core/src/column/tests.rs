
use super::*;

#[test]
fn gather_strings_reserves_room_for_future_rows() {
    let column = Column::str(vec!["first".into(), "second".into()]);
    let gathered = column.take_with_spare(&[1, 0], 1, 8).unwrap();
    assert!(gathered.equals(&Column::str(vec!["second".into(), "first".into()])));
}

#[test]
fn datetime_column_basics() {
    let c = Column::datetime(vec![10, 20, 30]).unwrap();
    assert_eq!(c.len(), 3);
    assert_eq!(c.dtype(), DType::Datetime);
    assert_eq!(c.as_datetime().unwrap(), &[10, 20, 30]);
    assert_eq!(c.get_f64(1), 20.0);
    assert_eq!(c.to_f64_vec().unwrap(), vec![10.0, 20.0, 30.0]);
    assert_eq!(c.slice_in_budget(1, 3, &mut crate::MemoryBudget::tracked()).unwrap(), Column::datetime(vec![20, 30]).unwrap());
    assert_eq!(c.take(&[2, 0]).unwrap(), Column::datetime(vec![30, 10]).unwrap());
}

#[test]
fn append_is_copy_on_write() {
    // A shared view must not see a later append (CoW), but an unshared column
    // grows in place.
    let mut a = Column::f64(vec![1.0, 2.0]);
    let view = a.clone(); // shares the Arc buffer
    a.append_in_budget(&Column::f64(vec![3.0]), &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(a.as_f64().unwrap(), &[1.0, 2.0, 3.0]);
    assert_eq!(view.as_f64().unwrap(), &[1.0, 2.0]); // view unchanged
}

#[test]
fn datetime_append_same_dtype_only() {
    let mut budget = crate::MemoryBudget::tracked();
    let mut a = Column::datetime(vec![1]).unwrap();
    a.append_in_budget(&Column::datetime(vec![2, 3]).unwrap(), &mut budget).unwrap();
    assert_eq!(a, Column::datetime(vec![1, 2, 3]).unwrap());
    assert!(a.append_in_budget(&Column::i64(vec![4]), &mut budget).is_err());
}

#[test]
fn to_datetime_parses_strings() {
    let c = Column::str(vec!["2020-01-01".into(), "2020-01-02 03:04:05".into()]);
    let dt = c.to_datetime_in(&crate::tz::Tz::Utc).unwrap();
    assert_eq!(dt.dtype(), DType::Datetime);
    assert_eq!(dt.len(), 2);
    // idempotent on an already-datetime column
    assert_eq!(dt.to_datetime_in(&crate::tz::Tz::Utc).unwrap(), dt);
}

#[test]
fn to_datetime_errors() {
    assert!(Column::str(vec!["not-a-date".into()])
        .to_datetime_in(&crate::tz::Tz::Utc)
        .is_err());
    assert!(Column::i64(vec![1, 2]).to_datetime_in(&crate::tz::Tz::Utc).is_err());
}

#[test]
fn cast_between_dtypes_and_errors() {
    // no-op when already the target dtype
    let f = Column::f64(vec![1.0, 2.0]);
    assert_eq!(f.cast(DType::F64).unwrap(), f);

    // -> F64
    assert_eq!(
        Column::i64(vec![3]).cast(DType::F64).unwrap(),
        Column::f64(vec![3.0])
    );
    assert_eq!(
        Column::bool(vec![true, false]).cast(DType::F64).unwrap(),
        Column::f64(vec![1.0, 0.0])
    );
    // Str -> F64 PARSES (explicit astype): a valid number converts, a
    // blank cell -> NaN, and a non-empty non-numeric string raises rather
    // than funnelling silently to NaN.
    let parsed = Column::str(vec!["1.5".into(), "".into()])
        .cast(DType::F64)
        .unwrap();
    assert_eq!(parsed.dtype(), DType::F64);
    let pv = parsed.to_f64_vec().unwrap();
    assert_eq!(pv[0], 1.5);
    assert!(pv[1].is_nan());
    assert!(Column::str(vec!["a".into()]).cast(DType::F64).is_err());

    // -> I64 (F64 / F32 require exact integral values, Bool / Datetime; Str parses, see below)
    assert!(matches!(
        Column::f64(vec![2.9]).cast(DType::I64),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(matches!(
        Column::f32(vec![2.9]).cast(DType::I64),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert_eq!(
        Column::f64(vec![2.0]).cast(DType::I64).unwrap(),
        Column::i64(vec![2])
    );
    assert_eq!(
        Column::f32(vec![2.0]).cast(DType::I64).unwrap(),
        Column::i64(vec![2])
    );
    assert!(Column::f32(vec![f32::NAN]).cast(DType::I64).is_err()); // non-finite
    assert_eq!(
        Column::bool(vec![true]).cast(DType::I64).unwrap(),
        Column::i64(vec![1])
    );
    assert_eq!(
        Column::datetime(vec![5]).unwrap().cast(DType::I64).unwrap(),
        Column::i64(vec![5])
    );
    assert!(Column::str(vec!["x".into()]).cast(DType::I64).is_err());

    // -> Bool (F64 / I64; Str errors)
    assert_eq!(
        Column::f64(vec![0.0, 1.5]).cast(DType::Bool).unwrap(),
        Column::bool(vec![false, true])
    );
    assert_eq!(
        Column::i64(vec![0, 2]).cast(DType::Bool).unwrap(),
        Column::bool(vec![false, true])
    );
    assert!(Column::str(vec!["x".into()]).cast(DType::Bool).is_err());

    // -> Utf8 (every source variant of to_string_vec)
    assert_eq!(
        Column::f64(vec![1.5]).cast(DType::Utf8).unwrap(),
        Column::str(vec!["1.5".into()])
    );
    assert_eq!(
        Column::i64(vec![7]).cast(DType::Utf8).unwrap(),
        Column::str(vec!["7".into()])
    );
    assert_eq!(
        Column::bool(vec![true, false]).cast(DType::Utf8).unwrap(),
        Column::str(vec!["True".into(), "False".into()])
    );
    let dt_str = Column::datetime(vec![0]).unwrap().cast(DType::Utf8).unwrap();
    assert_eq!(dt_str.dtype(), DType::Utf8);
    assert_eq!(dt_str.len(), 1);

    // -> Datetime (delegates to to_datetime)
    assert_eq!(
        Column::str(vec!["2020-01-01".into()])
            .cast(DType::Datetime)
            .unwrap()
            .dtype(),
        DType::Datetime
    );
}

#[test]
fn cast_str_to_numeric_parses_blanks_and_rejects() {
    let s = |xs: &[&str]| Column::str(xs.iter().map(|x| x.to_string()).collect());

    // a valid number parses, a blank cell -> NaN.
    let f32c = s(&["3.25", "  "]).cast(DType::F32).unwrap();
    assert_eq!(f32c.dtype(), DType::F32);
    let f32v = f32c.to_f64_vec().unwrap();
    assert_eq!(f32v[0], 3.25);
    assert!(f32v[1].is_nan());

    // I32: a valid integer parses, a blank cell is NA (validity), and an
    // out-of-i32-range value raises.
    let i32c = s(&["5", "", "-7"]).cast(DType::I32).unwrap();
    assert_eq!(i32c.dtype(), DType::I32);
    assert_eq!(i32c.to_f64_vec().unwrap()[0], 5.0);
    assert!(!i32c.is_valid(1)); // blank -> NA
    assert_eq!(i32c.to_f64_vec().unwrap()[2], -7.0);
    assert!(s(&["9999999999"]).cast(DType::I32).is_err()); // > i32::MAX

    // int target rejects a non-integral / non-numeric literal (no truncation).
    assert!(s(&["1.5"]).cast(DType::I64).is_err());
    assert!(s(&["abc"]).cast(DType::I64).is_err());
    assert!(s(&["nope"]).cast(DType::F32).is_err());
}

#[test]
fn equals_treats_nan_as_equal() {
    let a = Column::f64(vec![1.0, f64::NAN]);
    let b = Column::f64(vec![1.0, f64::NAN]);
    assert!(a.equals(&b)); // NaN == NaN here ...
    assert_ne!(a, b); // ... but derived PartialEq says NaN != NaN
    assert!(!a.equals(&Column::f64(vec![1.0]))); // length mismatch
    assert!(Column::i64(vec![1, 2]).equals(&Column::i64(vec![1, 2]))); // non-F64 fallback
    assert!(!Column::i64(vec![1]).equals(&Column::str(vec!["1".into()]))); // dtype mismatch
}

#[test]
fn typed_accessors_reject_wrong_variant() {
    let f = Column::f64(vec![1.0]);
    assert!(f.as_bool().is_none());
    assert!(f.as_i64().is_none());
    assert!(f.str_at(0).is_none());
    assert!(f.as_datetime().is_none());
    assert!(Column::bool(vec![true]).as_f64().is_none());
    assert!(Column::f64(vec![]).is_empty());
}

#[test]
fn per_variant_get_slice_take() {
    // get_f64 across the Bool / I64 / Str / F64 arms
    assert_eq!(Column::f64(vec![2.5]).get_f64(0), 2.5);
    assert_eq!(Column::bool(vec![true, false]).get_f64(0), 1.0);
    assert_eq!(Column::i64(vec![5]).get_f64(0), 5.0);
    assert!(Column::str(vec!["x".into()]).get_f64(0).is_nan());

    // slice / take across Bool / I64 / Str
    let mut budget = crate::MemoryBudget::tracked();
    assert_eq!(
        Column::bool(vec![true, false, true]).slice_in_budget(1, 3, &mut budget).unwrap(),
        Column::bool(vec![false, true])
    );
    assert_eq!(
        Column::i64(vec![1, 2, 3]).take(&[2, 0]).unwrap(),
        Column::i64(vec![3, 1])
    );
    assert_eq!(
        Column::str(vec!["a".into(), "b".into(), "c".into()]).take(&[1, 2]).unwrap(),
        Column::str(vec!["b".into(), "c".into()])
    );
    assert_eq!(
        Column::str(vec!["a".into(), "b".into()]).slice_in_budget(0, 1, &mut budget).unwrap(),
        Column::str(vec!["a".into()])
    );

    // to_f64_vec Bool / I64 arms
    assert_eq!(Column::bool(vec![true, false]).to_f64_vec().unwrap(), vec![1.0, 0.0]);
    assert_eq!(Column::i64(vec![3, 4]).to_f64_vec().unwrap(), vec![3.0, 4.0]);
}

#[test]
fn a_false_cell_reads_as_zero() {
    assert_eq!(Column::bool(vec![true, false]).get_f64(1), 0.0);
}

#[test]
fn boolean_append_keeps_cells_in_input_order() {
    let mut a = Column::bool(vec![true]);
    a.append_in_budget(&Column::bool(vec![false, true]), &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(a.as_bool().unwrap(), &[true, false, true]);
}

#[test]
fn epoch_to_datetime_and_to_string_vec() {
    // epoch_to_datetime over int64 and float64 epochs; non-numeric dtypes error.
    assert!(Column::i64(vec![1, 2]).epoch_to_datetime(crate::datetime::EpochUnit::Seconds).is_ok());
    assert!(Column::f64(vec![1.0, 2.0]).epoch_to_datetime(crate::datetime::EpochUnit::Seconds).is_err());
    assert!(Column::bool(vec![true]).epoch_to_datetime(crate::datetime::EpochUnit::Seconds).is_err());
    // epoch_to_datetime_rounded preserves a fractional second; integers agree.
    assert_eq!(
        Column::f64(vec![1.5])
            .astype(crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors: crate::DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve })
            .unwrap(),
        Column::datetime(vec![1_500_000_000]).unwrap()
    );
    assert_eq!(
        Column::i64(vec![2]).epoch_to_datetime(crate::datetime::EpochUnit::Seconds).unwrap(),
        Column::datetime(vec![2_000_000_000]).unwrap()
    );
    assert_eq!(
        Column::i64(vec![3]).astype(crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors: crate::DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve }).unwrap(),
        Column::datetime(vec![3_000_000_000]).unwrap()
    );
    assert!(matches!(crate::datetime::EpochUnit::parse("weeks"), Err(VolasError::Value(_))));
    assert!(Column::bool(vec![true])
        .astype(crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors: crate::DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve })
        .is_err());
    // Explicit ingestion can mask a non-finite epoch in coercing mode.
    let options = |errors| crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors, nan_to_na: crate::FloatNaNMode::Preserve };
    let floating = Column::f64(vec![f64::NAN, 2.0]);
    assert!(floating.epoch_to_datetime(crate::datetime::EpochUnit::Seconds).is_err());
    assert!(matches!(floating.astype(options(crate::DatetimeParseErrors::Raise)), Err(VolasError::InvalidCastValue(_))));
    let fnan = floating.astype(options(crate::DatetimeParseErrors::Coerce)).unwrap();
    assert!(!fnan.is_valid(0) && fnan.is_valid(1) && fnan.null_count() == 1);
    let fnan_r = nullable_f64([None, Some(1.5)])
        .astype(options(crate::DatetimeParseErrors::Raise))
        .unwrap();
    assert!(!fnan_r.is_valid(0) && fnan_r.is_valid(1));
    let ina = Column::i64_masked(vec![0, 100], Validity::from_valid_iter(2, [false, true]).unwrap())
        .epoch_to_datetime(crate::datetime::EpochUnit::Seconds)
        .unwrap();
    assert!(!ina.is_valid(0) && ina.is_valid(1)); // NA-bit -> NaT, not epoch 0 -> 1970
    let ina_r = Column::i64_masked(vec![5, 0], Validity::from_valid_iter(2, [true, false]).unwrap())
        .astype(crate::CastTarget::Ingest { unit: crate::datetime::EpochUnit::Seconds, format: None, tz: &crate::Tz::Utc, errors: crate::DatetimeParseErrors::Raise, nan_to_na: crate::FloatNaNMode::Preserve })
        .unwrap();
    assert!(ina_r.is_valid(0) && !ina_r.is_valid(1));
    // an all-NA float column is all NaT
    assert_eq!(
        nullable_f64([None, None])
            .astype(options(crate::DatetimeParseErrors::Raise))
            .unwrap()
            .null_count(),
        2
    );
    // to_string_vec renders each supported dtype.
    assert_eq!(
        Column::str(vec!["a".into()]).to_string_vec(),
        vec!["a".to_string()]
    );
    assert_eq!(
        Column::f64(vec![1.5]).to_string_vec(),
        vec!["1.5".to_string()]
    );
    assert_eq!(Column::i64(vec![3]).to_string_vec(), vec!["3".to_string()]);
}

mod mutations;

#[test]
fn cumulatives_preserve_dtype() {
    // i64 stays i64, computed natively
    assert_eq!(
        Column::i64(vec![1, 2, 3, 4]).cumsum().unwrap(),
        Column::i64(vec![1, 3, 6, 10])
    );
    assert_eq!(
        Column::i64(vec![3, 1, 4, 1]).cummax().unwrap(),
        Column::i64(vec![3, 3, 4, 4])
    );
    assert_eq!(
        Column::i64(vec![3, 1, 4, 1]).cummin().unwrap(),
        Column::i64(vec![3, 1, 1, 1])
    );
    assert_eq!(
        Column::i64(vec![1, 2, 3]).cumprod().unwrap(),
        Column::i64(vec![1, 2, 6])
    );
    // A real NA leaves a gap while keeping the state across it.
    for (operation, inputs, expected) in [
        (crate::Reduction::Sum, vec![1., 2., 4.], vec![1., 3., 7.]),
        (crate::Reduction::Max, vec![1., 4., 2.], vec![1., 4., 4.]),
        (crate::Reduction::Min, vec![3., 1.], vec![3., 1.]),
        (crate::Reduction::Prod, vec![2., 3.], vec![2., 6.]),
    ] {
        let mut source: Vec<_> = inputs.into_iter().map(Some).collect();
        source.insert(1, None);
        let mut output: Vec<_> = expected.into_iter().map(Some).collect();
        output.insert(1, None);
        let input = nullable_f64(source);
        assert_eq!(input.cumulatively_reduce(operation, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(),
            nullable_f64(output));
    }
    let poisoned = Column::f64(vec![1.0, f64::NAN, 2.0, 4.0]).cumsum().unwrap();
    assert!((1..4).all(|row| poisoned.is_valid(row) && poisoned.get_f64(row).is_nan()));
    // bool is treated as i64 (pandas bool.cumsum -> int64); str -> error
    assert_eq!(
        Column::bool(vec![true, false, true]).cumsum().unwrap(),
        Column::i64(vec![1, 1, 2])
    );
    assert!(Column::str(vec!["a".into()]).cumsum().is_err());
}

#[test]
fn abs_preserves_dtype_and_never_wraps() {
    assert!(Column::f64(vec![-1.0, f64::NAN, 2.0])
        .abs()
        .unwrap()
        .equals(&Column::f64(vec![1.0, f64::NAN, 2.0])));
    // abs(i64::MIN) has no int64 result: an overflow error, not
    // the pandas / NumPy wrap back to i64::MIN
    assert_eq!(Column::i64(vec![-3, 4]).abs().unwrap(), Column::i64(vec![3, 4]));
    assert!(matches!(Column::i64(vec![i64::MIN]).abs(), Err(VolasError::Overflow(_))));
}

#[test]
fn round_preserves_dtype() {
    // f64 banker's, NaN passthrough
    assert!(Column::f64(vec![0.5, 1.5, 2.5, f64::NAN])
        .round(0)
        .unwrap()
        .equals(&Column::f64(vec![0.0, 2.0, 2.0, f64::NAN])));
    // i64 identity at decimals>=0; banker's-to-multiple at negative decimals
    assert_eq!(
        Column::i64(vec![7, 8]).round(0).unwrap(),
        Column::i64(vec![7, 8])
    );
    assert_eq!(
        Column::i64(vec![15, 25, 35, 45, 5]).round(-1).unwrap(),
        Column::i64(vec![20, 20, 40, 40, 0])
    );
    assert_eq!(
        Column::i64(vec![16, 13]).round(-1).unwrap(),
        Column::i64(vec![20, 10])
    ); // r>half / r<half
    assert_eq!(
        Column::i64(vec![-15, -25]).round(-1).unwrap(),
        Column::i64(vec![-20, -20])
    ); // negative
    assert_eq!(
        Column::i64(vec![123]).round(-25).unwrap(),
        Column::i64(vec![0])
    ); // 10^25 overflows -> 0
    assert_eq!(
        Column::bool(vec![true, false]).round(0).unwrap(),
        Column::bool(vec![true, false])
    ); // bool no-op
    assert!(Column::str(vec!["a".into()]).round(0).is_err());
}

#[test]
fn clip_preserves_dtype_or_promotes() {
    use DType::{F64, I64};
    // f64: both bounds, lo-only, hi-only, no bounds, NaN passthrough
    assert!(Column::f64(vec![-1.0, 1.0, 3.0, f64::NAN])
        .clip(Some(ClipBound::Float(0.0)), Some(ClipBound::Float(2.0)))
        .unwrap()
        .equals(&Column::f64(vec![0.0, 1.0, 2.0, f64::NAN])));
    assert_eq!(
        Column::f64(vec![-1.0, 5.0]).clip(Some(ClipBound::Float(0.0)), None).unwrap(),
        Column::f64(vec![0.0, 5.0])
    );
    assert_eq!(
        Column::f64(vec![-1.0, 5.0]).clip(None, Some(ClipBound::Float(2.0))).unwrap(),
        Column::f64(vec![-1.0, 2.0])
    );
    assert_eq!(
        Column::f64(vec![1.0, 5.0]).clip(None, None).unwrap(),
        Column::f64(vec![1.0, 5.0])
    );
    // i64 with integral bounds stays int
    assert_eq!(
        Column::i64(vec![1, 5, 9])
            .clip(Some(ClipBound::Float(2.0)), Some(ClipBound::Float(8.0)))
            .unwrap(),
        Column::i64(vec![2, 5, 8])
    );
    // i64 with a non-integral bound promotes to float (pandas)
    let p = Column::i64(vec![1, 5, 9]).clip(Some(ClipBound::Float(2.5)), None).unwrap();
    assert_eq!(p.dtype(), F64);
    assert_eq!(p, Column::f64(vec![2.5, 5.0, 9.0]));
    let _ = I64;
    // bool stays bool: clip(F,T) no-op, clip(T,T) forces true, clip(F,F) forces false
    assert_eq!(
        Column::bool(vec![true, false])
            .clip(Some(ClipBound::Float(0.0)), Some(ClipBound::Float(1.0)))
            .unwrap(),
        Column::bool(vec![true, false])
    );
    assert_eq!(
        Column::bool(vec![true, false])
            .clip(Some(ClipBound::Float(1.0)), Some(ClipBound::Float(1.0)))
            .unwrap(),
        Column::bool(vec![true, true])
    );
    assert_eq!(
        Column::bool(vec![true, false])
            .clip(Some(ClipBound::Float(0.0)), Some(ClipBound::Float(0.0)))
            .unwrap(),
        Column::bool(vec![false, false])
    );
    assert_eq!(
        Column::bool(vec![true, false]).clip(None, None).unwrap(),
        Column::bool(vec![true, false])
    );
    assert!(Column::str(vec!["a".into()]).clip(None, None).is_err());
}

#[test]
fn selection_infers_dtype_from_the_picked_replacement() {
    let cond = [true, false, true];
    let a = Column::i64(vec![1, 2, 3]);
    // Aligned integers preserve I64 and an aligned float replacement promotes to F64.
    assert_eq!(
        select_aligned(&a, &cond, &Column::i64(vec![10, 20, 30]))
            .unwrap(),
        Column::i64(vec![1, 20, 3])
    );
    assert_eq!(
        select_aligned(&a, &cond, &Column::f64(vec![10.0, 20.0, 30.0])).unwrap(),
        Column::f64(vec![1.0, 20.0, 3.0])
    );
    // target F64
    assert_eq!(
        select_aligned(&Column::f64(vec![1.0, 2.0, 3.0]), &cond, &Column::f64(vec![10.0, 20.0, 30.0]))
            .unwrap(),
        Column::f64(vec![1.0, 20.0, 3.0])
    );
    // An unselected fractional replacement does not participate.
    assert_eq!(select_aligned(&a, &cond, &Column::f64(vec![1.5, 2.0, 3.0])).unwrap(),
        Column::f64(vec![1.0, 2.0, 3.0]));
}

#[test]
fn binary_and_div_dtype() {
    use DType::{F64, I64};
    let a = Column::i64(vec![5, 7]);
    let b = Column::i64(vec![2, 3]);
    assert_eq!(a.binary(&b, BinOp::Add).unwrap(), Column::i64(vec![7, 10]));
    assert_eq!(a.binary(&b, BinOp::Sub).unwrap(), Column::i64(vec![3, 4]));
    assert_eq!(a.binary(&b, BinOp::Mul).unwrap(), Column::i64(vec![10, 21]));
    // int + float -> f64
    let r = a.binary(&Column::f64(vec![2.0, 3.0]), BinOp::Add).unwrap();
    assert_eq!(r.dtype(), F64);
    assert_eq!(r, Column::f64(vec![7.0, 10.0]));
    // integer overflow raises, never the pandas wrap
    assert!(matches!(
        Column::i64(vec![i64::MAX]).binary(&Column::i64(vec![1]), BinOp::Add),
        Err(VolasError::Overflow(_))
    ));
    // div is always float
    let mut budget = crate::MemoryBudget::tracked();
    assert_eq!(a.arith_in_budget(Operand::Column(&b), ArithOp::Div, &mut budget).unwrap().dtype(), F64);
    assert_eq!(a.arith_in_budget(Operand::Column(&b), ArithOp::Div, &mut budget).unwrap(), Column::f64(vec![2.5, 7.0 / 3.0]));
    let _ = I64;
}

#[test]
fn reductions_carry_result_dtype() {
    use Scalar::{Bool as SB, F64, I64};
    // sum / prod: float -> F64; int / bool -> I64; non-numeric -> F64 (f64 fallback)
    assert_eq!(nullable_f64([Some(1.), None, Some(2.)]).reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), F64(3.0));
    assert!(matches!(Column::f64(vec![1., f64::NAN, 2.]).reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), F64(value) if value.is_nan()));
    assert_eq!(Column::i64(vec![1, 2, 3]).reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(6));
    assert_eq!(Column::bool(vec![true, false, true]).reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(2));
    assert!(Column::str(vec!["a".into()]).reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).is_err());
    assert_eq!(Column::f64(vec![2.0, 3.0]).reduce(crate::Reduction::Prod, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), F64(6.0));
    assert_eq!(Column::i64(vec![2, 3, 4]).reduce(crate::Reduction::Prod, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(24));
    assert_eq!(Column::bool(vec![true, true]).reduce(crate::Reduction::Prod, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(1));
    assert!(Column::str(vec!["a".into()]).reduce(crate::Reduction::Prod, None, Default::default(), &mut crate::MemoryBudget::tracked()).is_err());
    // min / max keep dtype: int -> I64, bool -> Bool, float -> F64
    assert_eq!(Column::i64(vec![3, 1, 2]).reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(1));
    assert_eq!(Column::i64(vec![3, 1, 2]).reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(3));
    assert_eq!(
        Column::bool(vec![true, false, true]).reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(),
        SB(false)
    ); // AND
    assert_eq!(
        Column::bool(vec![true, false, true]).reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(),
        SB(true)
    ); // OR
    assert_eq!(Column::f64(vec![3.0, 1.0]).reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), F64(1.0));
    assert!(matches!(
        Column::str(vec!["a".into()]).reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()),
        Err(VolasError::DType(_))
    ));
    assert_eq!(
        Column::str(vec![]).reduce_extreme(true, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(),
        Column::str_from_options_in_budget([None], &mut crate::MemoryBudget::tracked()).unwrap(),
    );
    // Empty extrema retain their dtype in the missing scalar.
    assert!(matches!(Column::i64(vec![]).reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::NA(DType::I64)));
    assert!(matches!(Column::bool(vec![]).reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::NA(DType::Bool)));
    assert!(matches!(Column::f64(vec![]).reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::NA(DType::F64)));
}

#[test]
fn f32_i32_columns() {
    use Scalar::{F32, I32, I64};
    let f = Column::f32(vec![1.5, 2.5, 3.5]);
    let i = Column::i32(vec![3, 1, 4]);
    // storage basics
    assert_eq!((f.dtype(), i.dtype(), f.len()), (DType::F32, DType::I32, 3));
    assert_eq!(f.to_f64_vec().unwrap(), vec![1.5, 2.5, 3.5]);
    assert_eq!(i.get_f64(0), 3.0);
    let mut budget = crate::MemoryBudget::tracked();
    assert_eq!(f.slice_in_budget(0, 2, &mut budget).unwrap(), Column::f32(vec![1.5, 2.5]));
    assert_eq!(i.take(&[2, 0]).unwrap(), Column::i32(vec![4, 3]));
    assert_eq!(i.to_string_vec(), vec!["3", "1", "4"]);
    assert!(Column::f32(vec![f32::NAN]).equals(&Column::f32(vec![f32::NAN]))); // NaN == NaN
    let mut a = Column::f32(vec![1.0]);
    a.append_in_budget(&Column::f32(vec![2.0]), &mut budget).unwrap();
    assert_eq!(a, Column::f32(vec![1.0, 2.0]));
    // cast
    assert_eq!(
        Column::f64(vec![1.5]).cast(DType::F32).unwrap(),
        Column::f32(vec![1.5])
    );
    assert_eq!(
        Column::f64(vec![3.0]).cast(DType::I32).unwrap(),
        Column::i32(vec![3])
    );
    assert!(Column::f64(vec![2.5]).cast(DType::I32).is_err()); // non-integral
    assert!(Column::f64(vec![3e9]).cast(DType::I32).is_err()); // out of range
    assert_eq!(
        f.cast(DType::F64).unwrap(),
        Column::f64(vec![1.5, 2.5, 3.5])
    );
    // reductions: f32 -> F32; i32 sum -> I64 (promotes), min -> I32
    assert_eq!(f.reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), F32(7.5));
    assert_eq!(f.reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), F32(1.5));
    assert_eq!(i.reduce(crate::Reduction::Sum, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(8));
    assert_eq!(i.reduce(crate::Reduction::Prod, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I64(12));
    assert_eq!(i.reduce(crate::Reduction::Max, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), I32(4));
    // round / clip preserve dtype
    assert_eq!(
        Column::f32(vec![1.4, 2.6]).round(0).unwrap(),
        Column::f32(vec![1.0, 3.0])
    );
    assert_eq!(i.round(-1).unwrap().dtype(), DType::I32);
    assert_eq!(
        f.clip(Some(ClipBound::Float(2.0)), Some(ClipBound::Float(3.0))).unwrap(),
        Column::f32(vec![2.0, 2.5, 3.0])
    );
    assert_eq!(i.clip(Some(ClipBound::Float(2.0)), Some(ClipBound::Float(3.0))).unwrap().dtype(), DType::I32);
    // binary: same-dtype preserves
    assert_eq!(
        f.binary(&f, BinOp::Add).unwrap(),
        Column::f32(vec![3.0, 5.0, 7.0])
    );
    assert_eq!(
        i.binary(&i, BinOp::Add).unwrap(),
        Column::i32(vec![6, 2, 8])
    );
    // select (where/mask) in f32 / i32 target
    let cond = [true, false, true];
    assert_eq!(
        select_aligned(&f, &cond, &Column::f32(vec![0.0, 0.0, 0.0]))
            .unwrap(),
        Column::f32(vec![1.5, 0.0, 3.5])
    );
    assert_eq!(
        select_aligned(&i, &cond, &Column::i32(vec![0, 0, 0]))
            .unwrap(),
        Column::i32(vec![3, 0, 4])
    );
    // assignment (scatter, 1-elem source): f32 writes; i32 keeps the dtype (a
    // NaN write marks the cell NA, no float upcast), rejects a lossy value
    assert_eq!(
        f.scattered(&[1], &Column::f32(vec![9.0])).unwrap(),
        Column::f32(vec![1.5, 9.0, 3.5])
    );
    assert_eq!(
        i.scattered(&[1], &Column::bool(vec![true])).unwrap(),
        Column::i32(vec![3, 1, 4])
    );
    assert_eq!(
        i.scattered(&[1], &Column::f64(vec![9.0])).unwrap(),
        Column::i32(vec![3, 9, 4])
    );
    let i_na = i.scattered(&[0], &nullable_f64([None])).unwrap();
    assert!(i_na.dtype() == DType::I32 && !i_na.is_valid(0) && i_na.is_valid(1));
    assert!(i.scattered(&[0], &Column::f64(vec![2.5])).is_err());
    assert_eq!(
        f.scattered(&[0], &Column::bool(vec![false])).unwrap(),
        Column::f32(vec![0.0, 2.5, 3.5])
    );
    // remaining f32/i32 arms (both directions of slice/take, the other reductions,
    // sub/mul kernels through the trait, bool->i32, append/append_na)
    assert_eq!(f.get_f64(0), 1.5);
    assert_eq!(i.slice_in_budget(1, 3, &mut budget).unwrap(), Column::i32(vec![1, 4]));
    assert_eq!(f.take(&[2, 0]).unwrap(), Column::f32(vec![3.5, 1.5]));
    assert_eq!(f.to_string_vec(), vec!["1.5", "2.5", "3.5"]);
    assert_eq!(f.reduce(crate::Reduction::Prod, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), F32(13.125));
    assert!(matches!(Column::i32(vec![]).reduce(crate::Reduction::Min, None, Default::default(), &mut crate::MemoryBudget::tracked()).unwrap(), Scalar::NA(DType::I32)));
    assert_eq!(
        f.binary(&f, BinOp::Sub).unwrap(),
        Column::f32(vec![0.0, 0.0, 0.0])
    );
    assert_eq!(
        f.binary(&f, BinOp::Mul).unwrap(),
        Column::f32(vec![2.25, 6.25, 12.25])
    );
    assert_eq!(
        i.binary(&i, BinOp::Sub).unwrap(),
        Column::i32(vec![0, 0, 0])
    );
    assert_eq!(
        i.binary(&i, BinOp::Mul).unwrap(),
        Column::i32(vec![9, 1, 16])
    );
    assert_eq!(
        Column::bool(vec![true, false, true])
            .binary(&i, BinOp::Add)
            .unwrap(),
        Column::i32(vec![4, 1, 5])
    );
    // Aligned floats determine the output dtype; unused values are immaterial.
    assert_eq!(select_aligned(&i, &cond, &Column::f64(vec![0.0, 0.0, 0.0])).unwrap(),
        Column::f64(vec![3.0, 0.0, 4.0]));
    assert_eq!(select_aligned(&i, &cond, &Column::f64(vec![2.5, 0.0, 0.0])).unwrap(),
        Column::f64(vec![3.0, 0.0, 4.0]));
    assert_eq!(
        f.scattered(&[0], &Column::bool(vec![true])).unwrap(),
        Column::f32(vec![1.0, 2.5, 3.5])
    );
    let mut ii = Column::i32(vec![1]);
    ii.append_in_budget(&Column::i32(vec![2]), &mut budget).unwrap();
    assert_eq!(ii, Column::i32(vec![1, 2]));
    // another dtype appends through the lossless conversion; a lossy value raises
    let mut fa = Column::f32(vec![1.0]);
    fa.append_in_budget(&Column::i32(vec![2]), &mut budget).unwrap();
    assert_eq!(fa, Column::f32(vec![1.0, 2.0]));
    assert!(fa.append_in_budget(&Column::i32(vec![16_777_217]), &mut budget).is_err()); // not a float32
    assert_eq!(fa.len(), 2, "unchanged");
    let mut fm = Column::f32(vec![1.0]);
    fm.append_na(2);
    assert_eq!((fm.dtype(), fm.len()), (DType::F32, 3));
    assert!(fm.is_valid(0) && !fm.is_valid(1) && !fm.is_valid(2));
}

#[test]
fn bool_matches_pandas() {
    let b = || Column::bool(vec![true, false, true]);
    let c = Column::bool(vec![true, true, false]);
    // cumsum / cumprod -> int64 (counts / product)
    assert_eq!(b().cumsum().unwrap(), Column::i64(vec![1, 1, 2]));
    assert_eq!(b().cumprod().unwrap(), Column::i64(vec![1, 0, 0]));
    // cummax / cummin -> bool (running OR / AND)
    assert_eq!(b().cummax().unwrap(), Column::bool(vec![true, true, true]));
    assert_eq!(
        b().cummin().unwrap(),
        Column::bool(vec![true, false, false])
    );
    // abs -> bool (identity)
    assert_eq!(b().abs().unwrap(), b());
    // + is OR, * is AND, - is an error
    assert_eq!(
        b().binary(&c, BinOp::Add).unwrap(),
        Column::bool(vec![true, true, true])
    );
    assert_eq!(
        b().binary(&c, BinOp::Mul).unwrap(),
        Column::bool(vec![true, false, false])
    );
    assert!(b().binary(&c, BinOp::Sub).is_err());
    // bool / bool -> error; bool ∘ number promotes (bool acts as 0/1)
    assert!(b().arith_in_budget(Operand::Column(&c), ArithOp::Div, &mut crate::MemoryBudget::tracked()).is_err());
    assert_eq!(
        b().binary(&Column::i64(vec![1, 1, 1]), BinOp::Add).unwrap(),
        Column::i64(vec![2, 1, 2])
    );
    let f = b()
        .binary(&Column::f64(vec![1.0, 1.0, 1.0]), BinOp::Add)
        .unwrap();
    assert_eq!(f.dtype(), DType::F64);
    // where/mask with a bool fill stays bool (Column::select Bool target)
    let cond = [true, false, true];
    assert_eq!(
        select_aligned(&b(), &cond, &Column::bool(vec![false, false, false]))
            .unwrap(),
        Column::bool(vec![true, false, true])
    );
    assert!(Column::i64(vec![1]).as_bool_vec().is_err()); // non-bool -> error
}


#[test]
fn take_optional_every_dtype() {
    let gather = |column: Column, positions: &[Option<usize>]| {
        let mut budget = crate::MemoryBudget::tracked();
        column.optional_gather_in(positions.iter().copied(), &mut budget).unwrap()
    };
    // `Some(i)` gathers row i, `None` is a dtype-preserving NA — every arm.
    let idx = [Some(1), None, Some(0)];
    let f = gather(Column::f64(vec![1.5, 2.5]), &idx);
    assert!(f.is_valid(0) && !f.is_valid(1) && f.to_f64_vec().unwrap()[2] == 1.5);
    let f32c = gather(Column::f32(vec![1.5, 2.5]), &idx);
    assert!(f32c.is_valid(0) && !f32c.is_valid(1));
    let i = gather(Column::i64(vec![10, 20]), &idx);
    assert_eq!((i.is_valid(1), i.to_f64_vec().unwrap()[0]), (false, 20.0));
    let i32c = gather(Column::i32(vec![10, 20]), &idx);
    assert_eq!((i32c.is_valid(1), i32c.to_f64_vec().unwrap()[2]), (false, 10.0));
    let b = gather(Column::bool(vec![true, false]), &idx);
    assert!(!b.is_valid(1) && b.is_valid(2));
    let s = gather(Column::str(vec!["a".into(), "b".into()]), &idx);
    assert_eq!((s.to_string_vec()[0].as_str(), s.is_valid(1)), ("b", false));
    let d = gather(Column::datetime(vec![100, 200]).unwrap(), &idx);
    assert!(d.is_valid(0) && !d.is_valid(1));
    // a Some(i) pointing at a missing source cell stays missing
    let holey = Column::i64_masked(vec![0, 7], crate::validity::Validity::from_valid_iter(2, [false, true]).unwrap());
    let g = gather(holey, &[Some(0), Some(1)]);
    assert!(!g.is_valid(0) && g.is_valid(1));
}#[test]
fn get_i64_reads_every_integer_like_dtype() {
    assert_eq!(Column::i64(vec![7]).get_i64(0), 7);
    assert_eq!(Column::i32(vec![7]).get_i64(0), 7);
    assert_eq!(Column::datetime(vec![7]).unwrap().get_i64(0), 7);
    assert_eq!(Column::bool(vec![true]).get_i64(0), 1);
}

#[test]
fn floordiv_ignores_zero_divisor_when_dividend_is_missing() {
    let mut budget = crate::MemoryBudget::tracked();
    let present = Validity::from_valid_iter(2, [false, true]).unwrap();
    // A float64 conversion cannot represent the second dividend exactly.
    let dividend = Column::i64_masked(vec![0, (1 << 53) + 1], present.clone());
    let result = dividend.arith_in_budget(Operand::Column(&Column::i64(vec![0, 2])), ArithOp::FloorDiv, &mut budget).unwrap();
    assert_eq!(result, Column::i64_masked(vec![0, 1 << 52], present.clone()));

    let dividend = Column::i32_masked(vec![0, 4], present.clone());
    let result = dividend.arith_in_budget(Operand::Column(&Column::bool(vec![false, true])), ArithOp::FloorDiv, &mut budget).unwrap();
    assert_eq!(result, Column::i32_masked(vec![0, 4], present));
}

#[test]
fn binary_ops_reject_unequal_lengths() {
    // Every two-column operation owns one equal-length check: a mismatch is a
    // `Shape` error — never a truncated result, a panic, or an unchecked read.
    let mut budget = crate::MemoryBudget::tracked();
    let shape = |r: Result<Column>| matches!(r, Err(VolasError::Shape(_)));
    let (i2, i1) = (Column::i64(vec![1, 2]), Column::i64(vec![10]));
    let (f2, f1) = (Column::f64(vec![1.0, 2.0]), Column::f64(vec![10.0]));
    for op in [BinOp::Add, BinOp::Sub, BinOp::Mul] {
        assert!(shape(i2.binary(&i1, op)));
        assert!(shape(f2.binary(&f1, op)));
        assert!(shape(i1.binary(&i2, op)));
    }
    let (b2, b1) = (Column::bool(vec![true, false]), Column::bool(vec![true]));
    assert!(shape(b2.binary(&b1, BinOp::Add)));
    assert!(shape(i2.arith_in_budget(Operand::Column(&i1), ArithOp::Div, &mut budget)));
    assert!(shape(i2.arith_in_budget(Operand::Column(&i1), ArithOp::FloorDiv, &mut budget)));
    assert!(shape(f2.arith_in_budget(Operand::Column(&f1), ArithOp::FloorDiv, &mut budget)));
    let s3 = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    let s0 = Column::str(vec![]);
    let (d2, d1) = (Column::datetime(vec![1, 2]).unwrap(), Column::datetime(vec![1]).unwrap());
    for op in [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt] {
        assert!(shape(s3.compare_in_budget(Operand::Column(&s0), op, &mut budget)));
        assert!(shape(s0.compare_in_budget(Operand::Column(&s3), op, &mut budget)));
        assert!(shape(i2.compare_in_budget(Operand::Column(&i1), op, &mut budget)));
        assert!(shape(f1.compare_in_budget(Operand::Column(&f2), op, &mut budget)));
        assert!(shape(d2.compare_in_budget(Operand::Column(&d1), op, &mut budget)));
        assert!(shape(b2.compare_in_budget(Operand::Column(&b1), op, &mut budget)));
    }
    for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor] {
        assert!(shape(b2.logical_in_budget(Operand::Column(&b1), op, &mut budget)));
        assert!(shape(b1.logical_in_budget(Operand::Column(&b2), op, &mut budget)));
    }
    // equal lengths still pass the check
    assert_eq!(i2.binary(&i2, BinOp::Add).unwrap(), Column::i64(vec![2, 4]));
}

#[test]
fn string_views_render_both_boolean_values() {
    assert_eq!(Column::bool(vec![true, false]).to_string_vec(), ["True", "False"]);
}

#[test]
fn string_views_render_the_datetime_epoch() {
    let dt = Column::datetime(vec![0]).unwrap();
    assert_eq!(dt.to_string_vec(), ["1970-01-01 00:00:00"]);
}

#[test]
fn history_join_admits_an_exact_integer_at_the_float_boundary() {
    let integer = 1_i64 << 53;
    let a = Column::i64(vec![integer]);
    let b = Column::f64(vec![0.5]);
    a.check_join_lossless(&b).unwrap();
    let mut budget = crate::MemoryBudget::tracked();
    let mut scope = budget.scope();
    let mut sink = scope.sink("joined column bytes");
    let joined = a.join_lossless_in(&b, &mut sink, 0).unwrap();
    drop(sink);
    scope.commit();
    assert_eq!(joined.as_f64().unwrap(), [integer as f64, 0.5]);
}

#[test]
fn history_join_rejects_the_first_inexact_integer_above_the_float_boundary() {
    let integer = (1_i64 << 53) + 1;
    let float = Column::f64(vec![0.5]);
    let exact_check = float.check_join_lossless(&Column::i64(vec![integer]));
    assert!(matches!(
        exact_check,
        Err(crate::VolasError::PrecisionLoss(message)) if message == "9007199254740993 is not exactly representable as float64",
    ));
}

#[test]
fn scalar_reduction_materialization_rejects_text_and_datetime_dtypes_even_when_missing() {
    for dtype in [DType::Utf8, DType::Datetime] {
        let mut budget = crate::MemoryBudget::with_cap(0);
        for parts in [
            vec![(dtype, Scalar::NA(dtype))],
            vec![(DType::I64, Scalar::I64(1)), (dtype, Scalar::NA(dtype))],
        ] {
            assert!(matches!(Column::from_scalars_in_budget(&parts, &mut budget), Err(VolasError::DType(_))));
            assert_eq!(budget.ledger().committed(), 0);
        }
    }
}
