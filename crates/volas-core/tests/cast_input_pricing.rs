//! A cast priced before its input column is built uses the cast's own dtype rule and
//! layout: one fallible owner decides which dtypes a datetime ingestion reads, and the
//! text a cast to `str` writes is priced by the formatter that writes it.
mod support;

use support::{assert_reclaimed, capped_budget, tracked_budget};
use volas_core::{
    datetime::NAT, Buffer, CastTarget, Column, ColumnView, DType, MemoryBudget, Tz, Validity,
    VolasError,
};

fn nullable_i32<const N: usize>(cells: [Option<i32>; N]) -> Column {
    let values = Buffer::from_vec(cells.iter().map(|cell| cell.unwrap_or_default()).collect());
    let valid = Validity::from_valid_iter(N, cells.iter().map(Option::is_some)).unwrap();
    Column::from_i32_buffer(values, valid).unwrap()
}

fn utf8_buffer_bytes(rows: usize, payload: usize) -> u64 {
    ((rows + 1) * std::mem::size_of::<i64>() + payload) as u64
}

fn validity_bytes(n: usize) -> u64 {
    (n.div_ceil(64) * std::mem::size_of::<u64>()) as u64
}

/// One column of every dtype, two rows each, the second missing.
fn columns(new_york: bool) -> Vec<Column> {
    let text = if new_york { "2024-01-02 09:30" } else { "2024-01-02" };
    let budget = tracked_budget();
    let mut res = budget.try_reserve(0, "str").unwrap();
    let str_col = Column::str_from_options_funded([Some(text), None].into_iter(), &mut res).unwrap();
    drop(res);
    vec![
        Column::f64_with(vec![1.5, f64::NAN], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap(),
        Column::f32_with(vec![2.5, f32::NAN], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap(),
        Column::i64_from_options([Some(3), None]),
        nullable_i32([Some(4), None]),
        Column::bool_from_options([Some(true), None]),
        str_col,
        {
            let values = vec![1_704_187_800_000_000_000, NAT];
            let valid = Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap();
            Column::datetime_with(values, valid).unwrap()
        },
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
            let checked = target.check(dtype);
            let built = col.astype(target);
            match (checked, built) {
                (Err(VolasError::DType(planned)), Err(VolasError::DType(built))) => {
                    assert_eq!(planned, built, "{at}");
                    // A refused ingestion is refused before any budget is asked, never swallowed as ZeroCopy.
                    assert_eq!(
                        col.astype_funded(target, &MemoryBudget::with_cap_and_quantum(0, 1)),
                        Err(VolasError::DType(built)),
                        "{at}"
                    );
                }
                (Ok(()), Ok(out)) => {
                    assert_eq!(out.dtype(), DType::Datetime, "{at}");
                    assert!(!out.is_valid(1), "{at}: a missing cell is NaT");
                    if dtype == DType::Datetime {
                        assert_eq!(out.storage_identity(), col.storage_identity(), "{at}");
                        let admitted = tracked_budget();
                        let mut pre = col.clone();
                        pre.admit_on(&admitted, "pre-admit").unwrap();
                        admitted.reset_peak();
                        let before = admitted.report().reserved_bytes;
                        let reused = pre.astype_funded(target, &admitted).unwrap();
                        assert_eq!(reused.storage_identity(), col.storage_identity(), "{at}");
                        assert_eq!(admitted.report().reserved_bytes, before, "{at}");
                        assert_eq!(admitted.report().peak_reserved_bytes, before, "{at}");
                    } else {
                        let base_peak = (col.len() * std::mem::size_of::<i64>()) as u64;
                        let exact = capped_budget(base_peak + 1024);
                        let budgeted = col.astype_funded(target, &exact).unwrap();
                        assert!(budgeted.equals(&out), "{at}");
                        assert_eq!(
                            exact.report().reserved_bytes,
                            base_peak + validity_bytes(col.len()),
                            "{at}"
                        );
                        drop(budgeted);
                        assert_reclaimed(&exact);
                        let short = capped_budget(base_peak - 1);
                        assert!(matches!(col.astype_funded(target, &short), Err(VolasError::Memory(_))), "{at}");
                        assert_eq!(short.report().reserved_bytes, 0, "{at}");
                    }
                    if dtype == DType::Utf8 && zoned {
                        // a zone-less wall clock read in New York: five hours past UTC
                        assert!(
                            out.equals(&{
                                let values = vec![1_704_205_800_000_000_000, NAT];
                                let valid = Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap();
                                Column::datetime_with(values, valid).unwrap()
                            }),
                            "{at}: {out:?}"
                        );
                    }
                }
                (checked, built) => panic!("{at}: checked {checked:?}, built {:?}", built.map(|c| c.dtype())),
            }
        }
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
    let checked_err = target.check(DType::Bool).unwrap_err();
    let built_err = flags.astype(target).unwrap_err();
    assert!(matches!(&built_err, VolasError::DType(_)));
    assert_eq!(checked_err, built_err);
    let budget = capped_budget(0);
    assert_eq!(flags.astype_funded(target, &budget).unwrap_err(), built_err);
    assert_eq!(budget.report().reserved_bytes, 0);
}

/// Columns holding text-width edge values: halves, negative zero, subnormals, extremes,
/// and missing cells.
fn readable() -> Vec<Column> {
    let f64s = [0.5, -0.0, 5e-324, -2.225_073_858_507_201e-308, f64::MAX, f64::NAN, 1e21, 1.0];
    let f32s = [0.5f32, -0.0, 1e-45, f32::MAX, f32::NAN, 3.0];
    let i64s = [Some(i64::MIN), None, Some(0), Some(-7)];
    let i32s = [Some(i32::MIN), Some(9), None];
    let bools = [Some(true), Some(false), None];
    let stamps = [0, NAT, 1_704_187_800_123_456_789, -1];
    vec![
        Column::f64(f64s.to_vec()),
        Column::f32(f32s.to_vec()),
        Column::i64_from_options(i64s),
        nullable_i32(i32s),
        Column::bool_from_options(bools),
        Column::datetime_with(stamps.to_vec(), Validity::from_valid_iter(stamps.len(), stamps.iter().map(|&ns| ns != NAT)).unwrap()).unwrap(),
        Column::f64(vec![0.5, 1.5]),
    ]
}

#[test]
fn readable_text_matches_built_plan() {
    for col in readable() {
        let at = format!("{} {col:?}", col.dtype());
        let target = CastTarget::DType(DType::Utf8);
        let out = col.astype(target).unwrap();
        let ColumnView::Str(buf, _) = out.view() else { panic!("{at}: expected utf8") };
        let retained = utf8_buffer_bytes(col.len(), buf.buffers().1.len());
        let validity_lease = if col.has_missing() { validity_bytes(col.len()) } else { 0 };
        let peak = retained + validity_lease;
        assert_eq!(col.has_missing(), out.has_missing(), "{at}");
        // An exact peak admits the cast at its own bytes and refuses one byte less.
        let exact = capped_budget(peak);
        let admitted = col.astype_funded(target, &exact).unwrap();
        assert!(admitted.equals(&out), "{at}");
        assert_eq!(exact.report().reserved_bytes, peak, "{at}");
        assert_eq!(exact.report().peak_reserved_bytes, peak, "{at}");
        drop(admitted);
        assert_reclaimed(&exact);
        let short = capped_budget(peak - 1);
        assert!(matches!(col.astype_funded(target, &short), Err(VolasError::Memory(_))), "{at}");
        assert_eq!(short.report().reserved_bytes, 0, "{at}");
    }
    // Identity: an already-admitted text column cast to text charges zero extra bytes,
    // while an unadmitted column is admitted onto the caller ledger (AR-06).
    let mut text = Column::str(vec!["a".into()]);
    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    assert!(matches!(text.astype_funded(CastTarget::DType(DType::Utf8), &zero), Err(VolasError::Memory(_))));
    let probe = MemoryBudget::tracked_with_quantum(1);
    text.admit_on(&probe, "text probe").unwrap();
    let exact_bytes = probe.report().reserved_bytes;
    let exact = capped_budget(exact_bytes);
    text.admit_on(&exact, "text input").unwrap();
    let before = exact.report().reserved_bytes;
    let same = text.astype_funded(CastTarget::DType(DType::Utf8), &exact).unwrap();
    assert!(same.equals(&text));
    assert_eq!(exact.report().reserved_bytes, before);
}

#[test]
fn cast_plan_preserves_epoch_and_ingest_options() {
    use volas_core::datetime::EpochUnit;
    use volas_core::{DatetimeParseErrors, FloatNaNMode};

    // 1. Numeric epoch cast via astype_funded succeeds at exact buffer bytes.
    let epochs = Column::i64(vec![1_704_187_800, 1_704_187_860]);
    let epoch_target = CastTarget::Datetime {
        unit: EpochUnit::Seconds,
    };
    let exact_bytes = (2 * std::mem::size_of::<i64>()) as u64;
    let budget = capped_budget(exact_bytes);
    let out = epochs.astype_funded(epoch_target, &budget).unwrap();
    assert_eq!(out.dtype(), DType::Datetime);
    assert_eq!(
        out.as_datetime().unwrap(),
        &[1_704_187_800_000_000_000, 1_704_187_860_000_000_000]
    );
    assert_eq!(budget.report().reserved_bytes, exact_bytes);
    drop(out);
    assert_reclaimed(&budget);

    // 2. UTF-8 ingest with custom format, timezone, and Coerce errors produces exact timestamps.
    let ny = Tz::parse("America/New_York").unwrap();
    let text = Column::str(vec!["02/01/2024 09:30".into(), "not-a-date".into()]);
    let ingest_target = CastTarget::Ingest {
        unit: EpochUnit::Nanoseconds,
        format: Some("%d/%m/%Y %H:%M"),
        tz: &ny,
        errors: DatetimeParseErrors::Coerce,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let tb = tracked_budget();
    let parsed = text.astype_funded(ingest_target, &tb).unwrap();
    assert_eq!(parsed.dtype(), DType::Datetime);
    assert!(parsed.is_valid(0));
    assert!(!parsed.is_valid(1), "Coerce must turn unparseable text into NaT");
    // 2024-01-02 09:30 America/New_York == 2024-01-02 14:30 UTC
    assert_eq!(parsed.as_datetime().unwrap()[0], 1_704_205_800_000_000_000);
    drop(parsed);
    assert_reclaimed(&tb);
}

#[test]
fn signed_integer_casts_report_invalid_tails_before_range_overflow() {
    let tracked = tracked_budget();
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
        let mut res = tracked.try_reserve(0, "str").unwrap();
        let source = Column::str_from_options_funded(
            [None, Some(" "), Some(" +42 "), Some("-12")].into_iter(),
            &mut res,
        )
        .unwrap();
        drop(res);
        let out = source.astype(target).unwrap();
        assert_eq!(out.dtype(), dtype);
        assert_eq!(out.validity_mask(true).unwrap(), [false, false, true, true]);
        match out.view() {
            ColumnView::I32(values, _) => assert_eq!(&values[2..], &[42, -12]),
            ColumnView::I64(values, _) => assert_eq!(&values[2..], &[42, -12]),
            _ => panic!("expected signed integer output"),
        }
    }
}
