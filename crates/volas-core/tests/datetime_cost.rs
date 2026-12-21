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
    let mut budget = volas_core::MemoryBudget::tracked();
    let parser = datetime::Strptime::new_in_budget(&parser_format, &mut budget).unwrap();
    let (result, calls, _) = measure(|| parser.parse_in_budget(&input, &Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut budget));
    assert!(matches!(result, Err(volas_core::VolasError::Value(_))));
    assert!(calls <= groups * 10 + 8, "{calls} allocations for {groups} equivalent groups");
}

#[test]
fn a_minutes_offset_before_a_separator_is_parsed_once() {
    let mut budget = volas_core::MemoryBudget::tracked();
    let parser = datetime::Strptime::new_in_budget("%z %F", &mut budget).unwrap();
    let (ns, calls, _) = measure(|| parser.parse_in_budget("+0100 1970-01-01", &Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut budget).unwrap().unwrap());
    assert_eq!(ns, -3_600_000_000_000);
    assert_eq!(calls, 0);
}

#[test]
fn numeric_formatting_has_no_field_allocations() {
    let (out, calls, bytes) = measure(|| datetime::strftime(0, &Tz::Utc, "%F %T").unwrap());
    assert_eq!(out, "1970-01-01 00:00:00");
    assert!(calls <= 4, "{calls} allocations, {bytes} bytes");
}

#[test]
fn compiled_formats_allocate_only_final_text_and_parsing_allocates_nothing() {
    let (ledger_calls, _) = allocation::measure_ledger();
    let mut budget = volas_core::MemoryBudget::tracked();
    let formatter = datetime::Strftime::new_in_budget("%F %T", &mut budget).unwrap();
    let parser = datetime::Strptime::new_in_budget("%F %T", &mut budget).unwrap();
    for ns in [0, 1_234_000_000, i64::MAX, i64::MIN + 1_000_000_000] {
        let (text, calls, _) = measure(|| formatter.format(ns, &Tz::Utc).unwrap());
        // M15/M19: unbudgeted `format` allocates 1 final text buffer + 1 tracked ledger.
        assert_eq!(calls, 1 + ledger_calls, "{text}");
        let (got, calls, _) = measure(|| parser.parse_in_budget(&text, &Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut budget).unwrap().unwrap());
        assert_eq!(got, explicit_utc(&text, "%F %T").unwrap());
        assert_eq!(got, ns.div_euclid(1_000_000_000) * 1_000_000_000);
        assert_eq!(calls, 0);
    }
}

#[test]
fn zone_fields_write_into_the_final_text_buffer() {
    let (ledger_calls, _) = allocation::measure_ledger();
    let mut budget = volas_core::MemoryBudget::tracked();
    let fmt = datetime::Strftime::new_in_budget("%Z|%z|%:z|%::z|%:::z", &mut budget).unwrap();
    for tz in [Tz::Naive, Tz::Utc, Tz::Offset(-19_270), Tz::parse("America/New_York").unwrap()] {
        let (_, calls, _) = measure(|| fmt.format(0, &tz).unwrap());
        // The longest output may grow once; neither zone field allocates a String (+1 tracked ledger per M15/M19).
        assert!(calls <= 2 + ledger_calls, "{tz:?}: {calls}");
    }
    let fmt = datetime::Strftime::new_in_budget("%Z", &mut budget).unwrap();
    for tz in [Tz::Utc, Tz::Offset(-19_270), Tz::parse("America/New_York").unwrap()] {
        let (_, calls, _) = measure(|| fmt.format(0, &tz).unwrap());
        assert_eq!(calls, 1 + ledger_calls);
    }
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let mut budget = volas_core::MemoryBudget::tracked();
    Ok(volas_core::datetime::Strptime::new_in_budget(format, &mut budget)?
        .parse_in_budget(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut budget)?
        .expect("strict explicit parse yields an instant"))
}
