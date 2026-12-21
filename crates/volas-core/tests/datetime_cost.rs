//! Numeric fields write directly into the final text allocation.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::measure;
use volas_core::{datetime, Tz};

#[test]
fn an_exact_float_epoch_does_not_allocate() {
    let (ns, calls, bytes) = measure(|| datetime::epoch_float_to_ns(1.25, datetime::EpochUnit::Seconds).unwrap());
    assert_eq!(ns, 1_250_000_000);
    assert_eq!(calls, 0, "{bytes} bytes allocated");
}

#[test]
fn decimal_epoch_parsing_reads_digits_without_allocating() {
    let (ns, calls, bytes) = measure(|| datetime::epoch_text_to_ns("1.25", datetime::EpochUnit::Seconds).unwrap());
    assert_eq!(ns, 1_250_000_000);
    assert_eq!(calls, 0, "{bytes} bytes allocated");
}

#[test]
fn equivalent_offset_prefixes_do_not_repeat_the_same_parse() {
    let groups = 8;
    // +00 / 1 and +0 / 01 produce identical offset and minute fields.
    let parser_format = format!("{}X", "%#z%M".repeat(groups));
    let input = format!("{}Y", "+001".repeat(groups));
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime").unwrap();
    let parser = datetime::Strptime::new_funded(&parser_format, &mut res).unwrap();
    let (result, calls, _) = measure(|| parser.parse_funded(&input, &Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res));
    assert!(matches!(result, Err(volas_core::VolasError::Value(_))));
    assert!(calls <= groups * 10 + 8, "{calls} allocations for {groups} equivalent groups");
}

#[test]
fn a_minutes_offset_before_a_separator_is_parsed_once() {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime").unwrap();
    let parser = datetime::Strptime::new_funded("%z %F", &mut res).unwrap();
    let (ns, calls, _) = measure(|| parser.parse_funded("+0100 1970-01-01", &Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res).unwrap().unwrap());
    assert_eq!(ns, -3_600_000_000_000);
    assert_eq!(calls, 0);
}

#[test]
fn numeric_formatting_has_no_field_allocations() {
    let (ledger_calls, _) = allocation::measure_ledger();
    let (out, calls, bytes) = measure(|| datetime::strftime(0, &Tz::Utc, "%F %T").unwrap());
    assert_eq!(out, "1970-01-01 00:00:00");
    assert!(calls <= ledger_calls + 2, "{calls} allocations (ledger={ledger_calls}), {bytes} bytes");
}

#[test]
fn compiled_formats_allocate_only_final_text_and_parsing_allocates_nothing() {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "datetime").unwrap();
    let formatter = datetime::Strftime::new_funded("%F %T", &mut res).unwrap();
    let parser = datetime::Strptime::new_funded("%F %T", &mut res).unwrap();
    for ns in [0, 1_234_000_000, i64::MAX, i64::MIN + 1_000_000_000] {
        let (text, calls, _) = measure(|| {
            let mut out = String::new();
            formatter.format_into_funded(ns, &Tz::Utc, &mut out, &mut res).unwrap();
            out
        });
        assert_eq!(calls, 1, "{text}");
        let (got, calls, _) = measure(|| parser.parse_funded(&text, &Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res).unwrap().unwrap());
        assert_eq!(got, explicit_utc(&text, "%F %T").unwrap());
        assert_eq!(got, ns.div_euclid(1_000_000_000) * 1_000_000_000);
        assert_eq!(calls, 0);
    }
}

#[test]
fn zone_fields_write_into_the_final_text_buffer() {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strftime").unwrap();
    let fmt = datetime::Strftime::new_funded("%Z|%z|%:z|%::z|%:::z", &mut res).unwrap();
    for tz in [Tz::Naive, Tz::Utc, Tz::Offset(-19_270), Tz::parse("America/New_York").unwrap()] {
        let (_, calls, _) = measure(|| {
            let mut out = String::new();
            fmt.format_into_funded(0, &tz, &mut out, &mut res).unwrap();
            out
        });
        // Pre-sized output allocates once; neither zone field allocates a temporary String.
        assert!(calls <= 2, "{tz:?}: {calls}");
    }
    let fmt = datetime::Strftime::new_funded("%Z", &mut res).unwrap();
    for tz in [Tz::Utc, Tz::Offset(-19_270), Tz::parse("America/New_York").unwrap()] {
        let (_, calls, _) = measure(|| {
            let mut out = String::new();
            fmt.format_into_funded(0, &tz, &mut out, &mut res).unwrap();
            out
        });
        assert_eq!(calls, 1);
    }
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime")?;
    Ok(volas_core::datetime::Strptime::new_funded(format, &mut res)?
        .parse_funded(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res)?
        .expect("strict explicit parse yields an instant"))
}
