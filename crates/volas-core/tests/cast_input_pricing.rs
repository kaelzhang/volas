//! A cast priced before its input column is built uses the cast's own dtype rule and
//! layout: one fallible owner decides which dtypes a datetime ingestion reads, and the
//! text a cast to `str` writes is priced by the formatter that writes it.
use volas_core::{
    datetime::NAT, Buffer, Validity, plan_astype_unbuilt, plan_cast_unbuilt, text_cast_price, CastTarget, Column,
    ColumnOpAction, DType, MemoryBudget, TextCastCell, Tz, VolasError,
};

fn nullable_i32<const N: usize>(cells: [Option<i32>; N]) -> Column {
    let values = Buffer::from_vec(cells.iter().map(|cell| cell.unwrap_or_default()).collect());
    let valid = Validity::from_valid_iter(N, cells.iter().map(Option::is_some)).unwrap();
    Column::from_i32_buffer(values, valid).unwrap()
}

/// One column of every dtype, two rows each, the second missing.
fn columns(new_york: bool) -> Vec<Column> {
    let text = if new_york { "2024-01-02 09:30" } else { "2024-01-02" };
    vec![
        Column::f64_with(vec![1.5, f64::NAN], volas_core::Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap(),
        Column::f32_with(vec![2.5, f32::NAN], volas_core::Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap(),
        Column::i64_from_options([Some(3), None]),
        nullable_i32([Some(4), None]),
        Column::bool_from_options([Some(true), None]),
        Column::str_from_options([Some(text.to_owned()), None]),
        { let values = vec![1_704_187_800_000_000_000, NAT]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() },
    ]
}

#[test]
fn ingest_layout_has_one_fallible_owner() {
    let new_york = Tz::parse("America/New_York").unwrap();
    let targets = [
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc },
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Milliseconds, format: None, tz: &new_york },
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%Y-%m-%d %H:%M"), tz: &new_york },
        CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Milliseconds },
        CastTarget::DType(DType::Datetime),
    ];
    for target in targets {
        let zoned = matches!(target, CastTarget::Ingest { tz, .. } if *tz == new_york);
        for col in columns(zoned) {
            let dtype = col.dtype();
            let at = format!("{dtype} as {target:?}");
            let planned = plan_cast_unbuilt(target, Some(dtype), col.len());
            let built = col.astype(target);
            match (planned, built) {
                (Err(VolasError::DType(planned)), Err(VolasError::DType(built))) => {
                    assert_eq!(planned, built, "{at}");
                    assert_eq!(target.action(&col), Err(VolasError::DType(built.clone())), "{at}");
                    // A refused ingestion is refused before any budget is asked, never swallowed as ZeroCopy.
                    assert_eq!(
                        col.astype_in_budget(target, &mut MemoryBudget::with_cap(Some(0))),
                        Err(VolasError::DType(built)),
                        "{at}"
                    );
                }
                (Ok(action), Ok(out)) => {
                    let built = target.action(&col).unwrap();
                    assert!(action.persistent_bytes() >= built.persistent_bytes(), "{at}");
                    assert_eq!(out.dtype(), DType::Datetime, "{at}");
                    assert!(!out.is_valid(1), "{at}: a missing cell is NaT");
                    match action {
                        ColumnOpAction::ZeroCopy => assert_eq!(out.storage_identity(), col.storage_identity(), "{at}"),
                        ColumnOpAction::Materialize { .. } => {
                            let val_owners = if col.has_missing() && built.persistent_bytes() == (col.len() * 8) as u128 + volas_core::BUFFER_OWNER_BYTES {
                                8
                            } else {
                                0
                            };
                            let plan_owners = volas_core::BUFFER_OWNER_BYTES
                                + if built.persistent_bytes() > (col.len() * 8) as u128 + volas_core::BUFFER_OWNER_BYTES {
                                    volas_core::BUFFER_OWNER_BYTES + volas_core::VALIDITY_OWNER_BYTES
                                } else {
                                    0
                                };
                            assert_eq!(built.persistent_bytes() - plan_owners + val_owners, out.storage_bytes(), "{at}");
                            assert_eq!(action.transient_bytes(), 0, "{at}");
                        }
                    }
                    if dtype == DType::Utf8 && zoned {
                        // a zone-less wall clock read in New York: five hours past UTC
                        assert!(out.equals(&{ let values = vec![1_704_205_800_000_000_000, NAT]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }), "{at}: {out:?}");
                    }
                }
                (planned, built) => panic!("{at}: planned {planned:?}, built {:?}", built.map(|c| c.dtype())),
            }
        }
        // An input whose dtype is known only once built is planned at a row each.
        let unknown = plan_cast_unbuilt(target, None, 7).unwrap();
        assert_eq!(
            unknown.persistent_bytes(),
            7 * 8 + 8 + 2 * volas_core::BUFFER_OWNER_BYTES + volas_core::VALIDITY_OWNER_BYTES,
            "{target:?}"
        );
    }
    // Unit spelling is checked before an unbuilt or materialized cast target exists.
    assert!(matches!(volas_core::datetime::EpochUnit::parse("bogus"), Err(VolasError::Value(message))
        if message.contains("unknown epoch unit")));
    let target = CastTarget::Ingest {
        errors: volas_core::DatetimeParseErrors::Raise,
        nan_to_na: volas_core::FloatNaNMode::Preserve,
        unit: volas_core::datetime::EpochUnit::Nanoseconds,
        format: None,
        tz: &Tz::Utc,
    };
    let flags = Column::bool(vec![true, false]);
    let planned_err = plan_cast_unbuilt(target, Some(DType::Bool), flags.len()).unwrap_err();
    let built_err = flags.astype(target).unwrap_err();
    assert!(matches!(&built_err, VolasError::DType(_)));
    assert_eq!(planned_err, built_err);
    assert_eq!(target.action(&flags).unwrap_err(), built_err);
    let mut budget = MemoryBudget::with_cap(Some(0));
    assert_eq!(flags.astype_in_budget(target, &mut budget).unwrap_err(), built_err);
    assert_eq!(budget.committed(), 0);
}

/// Columns holding text-width edge values: halves, negative zero, subnormals, extremes,
/// and missing cells, each with the cells it was built from.
fn readable() -> Vec<(Column, Vec<TextCastCell>)> {
    let f64s = [0.5, -0.0, 5e-324, -2.225_073_858_507_201e-308, f64::MAX, f64::NAN, 1e21, 1.0];
    let f32s = [0.5f32, -0.0, 1e-45, f32::MAX, f32::NAN, 3.0];
    let i64s = [Some(i64::MIN), None, Some(0), Some(-7)];
    let i32s = [Some(i32::MIN), Some(9), None];
    let bools = [Some(true), Some(false), None];
    let stamps = [0, NAT, 1_704_187_800_123_456_789, -1];
    vec![
        (Column::f64(f64s.to_vec()), f64s.iter().map(|&x| TextCastCell::F64(x)).collect()),
        (Column::f32(f32s.to_vec()), f32s.iter().map(|&x| TextCastCell::F32(x)).collect()),
        (Column::i64_from_options(i64s), i64s.iter().map(|x| x.map_or(TextCastCell::Missing, TextCastCell::I64)).collect()),
        (nullable_i32(i32s), i32s.iter().map(|x| x.map_or(TextCastCell::Missing, TextCastCell::I32)).collect()),
        (Column::bool_from_options(bools), bools.iter().map(|x| x.map_or(TextCastCell::Missing, TextCastCell::Bool)).collect()),
        (Column::datetime_with(stamps.to_vec(), volas_core::Validity::from_valid_iter(stamps.len(), stamps.iter().map(|&ns| ns != NAT)).unwrap()).unwrap(),
         stamps.iter().map(|&ns| if ns == NAT { TextCastCell::Missing } else { TextCastCell::Datetime(ns) }).collect()),
        (Column::f64(vec![0.5, 1.5]), vec![TextCastCell::F64(0.5), TextCastCell::F64(1.5)]),
    ]
}

#[test]
fn readable_text_matches_built_plan() {
    // The exact price of readable values is the plan of the column built from them,
    // and the bytes its cast writes; unread values keep the widest-text bound.
    for (col, cells) in readable() {
        let at = format!("{} {col:?}", col.dtype());
        let price = text_cast_price(cells.iter().copied());
        let unbuilt = plan_astype_unbuilt(Some(col.dtype()), col.len(), DType::Utf8, Some(price));
        let built = CastTarget::DType(DType::Utf8).action(&col).unwrap();
        assert_eq!(unbuilt, built, "{at}");
        let out = col.astype(CastTarget::DType(DType::Utf8)).unwrap();
        let utf8_owners = volas_core::BUFFER_OWNER_BYTES
            + if price.payload_bytes > 0 { volas_core::BUFFER_OWNER_BYTES } else { 0 };
        let mask_words = if price.has_missing { (col.len().div_ceil(64) * 8) as u128 } else { 0 };
        assert_eq!(out.storage_bytes() - mask_words + utf8_owners, built.persistent_bytes(), "{at}");
        assert_eq!(price.has_missing, out.has_missing(), "{at}");
        let bound = plan_astype_unbuilt(Some(col.dtype()), col.len(), DType::Utf8, None);
        assert!(bound.persistent_bytes() >= built.persistent_bytes(), "{at}");
        // an exact plan admits the cast at its own bytes and refuses one byte less
        let peak = (built.persistent_bytes() + built.transient_bytes()) as u64;
        let target = CastTarget::DType(DType::Utf8);
        assert!(col.astype_in_budget(target, &mut MemoryBudget::with_cap(Some(peak))).is_ok(), "{at}");
        let short = col.astype_in_budget(target, &mut MemoryBudget::with_cap(Some(peak - 1)));
        assert!(matches!(short, Err(VolasError::Memory(_))), "{at}");
    }
    // Identity: a text column cast to text plans nothing.
    let text = Column::str(vec!["a".into()]);
    assert_eq!(plan_astype_unbuilt(Some(DType::Utf8), 1, DType::Utf8, None), ColumnOpAction::ZeroCopy);
    assert!(text.astype(CastTarget::DType(DType::Utf8)).unwrap().equals(&text));
}

#[test]
fn signed_integer_casts_report_invalid_tails_before_range_overflow() {
    for dtype in [DType::I32, DType::I64] {
        let target = CastTarget::DType(dtype);
        for sign in ["", "+", "-"] {
            for tail in ["x", "９", " 0", ".0", "+"] {
                let token = format!("{sign}99999999999999999999999{tail}");
                let source = Column::str(vec![token]);
                let error = source.astype(target).unwrap_err();
                assert!(matches!(error, VolasError::InvalidCastValue(_)), "{dtype}: {error}");
            }
            let source = Column::str(vec![format!(" {sign}99999999999999999999999 ")]);
            let error = source.astype(target).unwrap_err();
            assert!(matches!(error, VolasError::Overflow(_)), "{dtype}: {error}");
        }
        let source = Column::str_from_options([None, Some(" ".into()), Some(" +42 ".into()), Some("-12".into())]);
        let out = source.astype(target).unwrap();
        assert_eq!(out.dtype(), dtype);
        assert_eq!(out.validity_mask(true).unwrap(), [false, false, true, true]);
        match out.view() {
            volas_core::ColumnView::I32(values, _) => assert_eq!(&values[2..], &[42, -12]),
            volas_core::ColumnView::I64(values, _) => assert_eq!(&values[2..], &[42, -12]),
            _ => panic!("expected signed integer output"),
        }
    }
}
