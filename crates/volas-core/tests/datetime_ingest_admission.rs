//! Epoch syntax, precision priority, and explicit-format workspace admission.

use volas_core::datetime::{epoch_text_to_ns, EpochUnit};
use volas_core::{
    CastTarget, Column, DatetimeParseErrors, FloatNaNMode, MemoryBudget, Tz, VolasError,
};

fn target(format: Option<&str>, errors: DatetimeParseErrors) -> CastTarget<'_> {
    CastTarget::Ingest {
        unit: EpochUnit::Nanoseconds, format, tz: &Tz::Utc, errors, nan_to_na: FloatNaNMode::Preserve,
    }
}

#[test]
fn epoch_exponent_tails_must_be_digits_even_when_the_magnitude_overflows() {
    for mantissa in ["0", "0.000", "1", "-1.25"] {
        for exponent in [
            "+9223372036854775808x", "-9223372036854775809x", "9223372036854775807x",
            "5x", "99999999999999999999 junk", "99999999999999999999e5", "+-9223372036854775808999",
            "-9223372036854775809９", "+", "-",
        ] {
            let token = format!("{mantissa}e{exponent}");
            assert!(matches!(
                epoch_text_to_ns(&token, EpochUnit::Nanoseconds),
                Err(VolasError::Value(message)) if message == format!("could not parse epoch {token:?} (a decimal number)"),
            ), "{token}");
        }
        for exponent in ["+9223372036854775808", "-9223372036854775809"] {
            let token = format!("{mantissa}e{exponent}");
            let parsed = epoch_text_to_ns(&token, EpochUnit::Nanoseconds);
            if mantissa.starts_with('0') {
                assert_eq!(parsed.unwrap(), 0);
            } else if exponent.starts_with('+') {
                assert!(matches!(parsed, Err(VolasError::Overflow(message))
                    if message == format!("epoch {token} ns is outside the datetime64[ns] range")));
            } else {
                assert!(matches!(parsed, Err(VolasError::PrecisionLoss(_))));
            }
        }
    }
    assert_eq!(epoch_text_to_ns("+1.234567891e+0", EpochUnit::Seconds).unwrap(),
        1_000_000_000 + 234_567_891);
    assert_eq!(epoch_text_to_ns("-125e-2", EpochUnit::Seconds).unwrap(),
        -(1_000_000_000 + 250_000_000));
}

#[test]
fn a_discarded_fraction_takes_priority_over_near_and_far_epoch_overflow() {
    for (fraction, whole) in [
        ("9223372036854775808.1", "9223372036854775808"),
        ("-9223372036854775809.1", "-9223372036854775809"),
        ("9999999999999999999999.1", "9999999999999999999999"),
    ] {
        assert!(matches!(epoch_text_to_ns(fraction, EpochUnit::Nanoseconds), Err(VolasError::PrecisionLoss(_))));
        assert!(matches!(epoch_text_to_ns(whole, EpochUnit::Nanoseconds), Err(VolasError::Overflow(_))));
    }
    for (text, format) in [
        ("2262-04-11 23:47:16.8547758081", "%F %T%.f"),
        ("1677-09-21 00:12:43.1452241911", "%F %T%.f"),
        ("2400-01-01 00:00:00.0000000001", "%F %T%.f"),
    ] {
        let source = Column::str(vec![text.into()]);
        for format in [None, Some(format)] {
            for errors in [DatetimeParseErrors::Raise, DatetimeParseErrors::Coerce] {
                let result = source.astype(target(format, errors));
                match errors {
                    DatetimeParseErrors::Raise => assert!(matches!(result, Err(VolasError::PrecisionLoss(_)))),
                    DatetimeParseErrors::Coerce => assert!(!result.unwrap().is_valid(0)),
                }
            }
        }
    }
}

#[test]
fn explicit_format_tokens_must_fit_beside_the_output() {
    let fmt = format!("%F{}", "%%".repeat(16_384));
    let source = Column::str(vec![format!("1970-01-01{}", "%".repeat(16_384))]);
    let cap = (std::mem::size_of::<i64>() + 256) as u64;
    assert!(cap < 1024, "tight baseline cap should stay below 1024, got {cap}");
    let small = MemoryBudget::with_cap_and_quantum(cap, 1);
    let large = MemoryBudget::with_cap_and_quantum(2 * 1024 * 1024, 1);
    let cast = target(Some(&fmt), DatetimeParseErrors::Raise);
    assert!(matches!(source.astype_funded(cast, &small), Err(VolasError::Memory(message))
        if message.message.contains("strptime format tokens") && message.message.contains(&format!("{cap} bytes"))));
    assert_eq!(small.report().reserved_bytes, 0);
    let parsed = source.astype_funded(cast, &large).unwrap();
    assert!(parsed.is_valid(0));
    assert_eq!(parsed.as_datetime().unwrap(), [0]);
}

#[test]
fn explicit_offset_backtracking_has_its_own_workspace_beside_tokens() {
    // +010030 has both +01:00:30 and +01:00 prefixes. The literal 30
    // disambiguates them, so the winning offset is exactly one hour.
    let fmt = "%F %T %z30";
    let source = Column::str(vec!["1970-01-01 01:00:00 +010030".into()]);
    for errors in [DatetimeParseErrors::Raise, DatetimeParseErrors::Coerce] {
        let small = MemoryBudget::with_cap_and_quantum(1024, 1);
        let large = MemoryBudget::with_cap_and_quantum(8192, 1);
        let cast = target(Some(fmt), errors);
        assert!(matches!(source.astype_funded(cast, &small), Err(VolasError::Memory(message))
            if message.message.contains("strptime offset candidates") && message.message.contains("1024 bytes")));
        assert_eq!(small.report().reserved_bytes, 0);
        let parsed = source.astype_funded(cast, &large).unwrap();
        assert!(parsed.is_valid(0));
        assert_eq!(parsed.as_datetime().unwrap(), [0]);
    }
}

#[test]
fn an_empty_or_missing_text_column_does_not_compile_its_format() {
    let formats = [
        format!("%F{}", "%%".repeat(16_384)),
        format!("%Q{}", "%%".repeat(16_384)),
    ];
    let tracked = MemoryBudget::tracked();
    let mut res = tracked.try_reserve(0, "str").unwrap();
    let missing = Column::str_from_options_funded([None, None].into_iter(), &mut res).unwrap();
    drop(res);
    for format in &formats {
        let cast = target(Some(format), DatetimeParseErrors::Raise);
        for source in [Column::str(vec![]), missing.clone()] {
            let cap = 768u64;
            let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
            let out = source.astype_funded(cast, &budget).unwrap();
            assert_eq!(out.len(), source.len());
            assert_eq!(out.null_count(), source.len());
            assert!(budget.report().peak_reserved_bytes <= cap);
        }
    }
}

#[test]
fn frame_casts_admit_the_same_explicit_format_workspace_as_column_casts() {
    let fmt = format!("%F{}", "%%".repeat(16_384));
    let frame = volas_core::DataFrame::new(
        vec!["instant".into(), "value".into()],
        vec![Column::str(vec![format!("1970-01-02{}", "%".repeat(16_384))]), Column::i64(vec![7])],
        None,
    ).unwrap();
    let targets = [(0, target(Some(&fmt), DatetimeParseErrors::Raise))];
    let original_cap = MemoryBudget::with_cap_and_quantum(128, 1);
    assert!(matches!(frame.cast_columns_funded(&targets, &original_cap), Err(VolasError::Memory(_))));
    assert_eq!(original_cap.report().reserved_bytes, 0);
    let base = 768u64;
    let short = MemoryBudget::with_cap_and_quantum(base + 16_384 + 2048, 1);
    assert!(matches!(frame.cast_columns_funded(&targets, &short), Err(VolasError::Memory(message))
        if message.message.contains("strptime format tokens")));
    assert_eq!(short.report().reserved_bytes, 0);
    assert_eq!(frame.columns()[0].dtype(), volas_core::DType::Utf8);
    let enough = MemoryBudget::with_cap_and_quantum(2 * 1024 * 1024, 1);
    let cast = frame.cast_columns_funded(&targets, &enough).unwrap();
    assert_eq!(cast.columns()[0].as_datetime().unwrap(), [24 * 60 * 60 * 1_000_000_000]);
    assert_eq!(cast.columns()[1].as_i64().unwrap(), [7]);
    assert_eq!(cast.height(), 1);
}

#[allow(dead_code)]
#[path = "support/allocation.rs"]
mod allocation;

#[test]
fn explicit_datetime_coercion_skips_diagnostics_and_strict_errors_preview_text() {
    let long_input = "x".repeat(1_048_576);
    let long_format = "y".repeat(1_048_576);
    let input = Column::str(vec![long_input]);
    let control = Column::str(vec!["x".into()]);
    let cast = target(Some(&long_format), DatetimeParseErrors::Coerce);
    let budget = MemoryBudget::with_cap_and_quantum(1024, 1);
    let (coerced, calls, bytes) = allocation::measure(|| input.astype_funded(cast, &budget));
    let coerced = coerced.unwrap();
    assert_eq!((coerced.len(), coerced.null_count()), (1, 1));
    assert_eq!(coerced.dtype(), volas_core::DType::Datetime);
    let (short, short_calls, short_bytes) = allocation::measure(|| control.astype_funded(cast, &budget));
    assert_eq!(short.unwrap().null_count(), 1);
    assert_eq!((calls, bytes), (short_calls, short_bytes));
    assert!(bytes < 1024, "{calls} allocations requesting {bytes} bytes");

    let strict = MemoryBudget::with_cap_and_quantum(1024, 1);
    let cast = target(Some(&long_format), DatetimeParseErrors::Raise);
    let err = input.astype_funded(cast, &strict).unwrap_err();
    assert!(matches!(err, VolasError::Value(message)
        if message == format!("\"{}...\" does not match format \"{}...\"", "x".repeat(64), "y".repeat(64))));
    assert_eq!(strict.report().reserved_bytes, 0);
    let err = control.astype(target(Some("%Y"), DatetimeParseErrors::Raise)).unwrap_err();
    assert!(matches!(err, VolasError::Value(message) if message == "\"x\" does not match format \"%Y\""));

    let overflow = Column::str(vec![format!("3000-01-01{}", " ".repeat(65_536))]);
    for errors in [DatetimeParseErrors::Raise, DatetimeParseErrors::Coerce] {
        let err = overflow.astype(target(Some("%Y-%m-%d "), errors)).unwrap_err();
        assert!(matches!(err, VolasError::Overflow(message)
            if message == format!("\"3000-01-01{}...\" is outside the datetime64[ns] range", " ".repeat(54))));
    }
}

#[test]
fn explicit_datetime_coerces_a_missing_or_ambiguous_wall_clock_without_allocating() {
    use volas_core::datetime::Strptime;

    let tz = Tz::parse("America/New_York").unwrap();
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime").unwrap();
    let parser = Strptime::new_funded("%Y-%m-%d %H:%M", &mut res).unwrap();
    for (wall, anomaly) in [("2024-03-10 02:30", "DST gap"), ("2024-11-03 01:30", "DST fold")] {
        let (coerced, calls, bytes) = allocation::measure(|| {
            parser.parse_funded(wall, &tz, DatetimeParseErrors::Coerce, &mut res)
        });
        assert_eq!(coerced.unwrap(), None);
        assert_eq!((calls, bytes), (0, 0));
        assert!(matches!(
            parser.parse_funded(wall, &tz, DatetimeParseErrors::Raise, &mut res),
            Err(VolasError::Value(message)) if message.contains(anomaly) && message.contains("America/New_York")
        ));
    }
}
