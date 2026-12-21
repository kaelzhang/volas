//! Public entry points at the edges of their domain: a date at the end of the calendar.

/// A week-based date at the end of the calendar names no instant: an error, not an
/// overflow of the day arithmetic.
#[test]
fn a_week_date_at_the_end_of_the_calendar_is_no_instant() {
    for (text, format) in [
        ("+25252734927768524-W53-7", "%G-W%V-%u"),
        ("25252734927768524-W53-7", "%G-W%V-%u"),
        ("-25252734927768524-W01-1", "%G-W%V-%u"),
        ("25252734927768524 53 6", "%Y %U %w"),
        ("25252734927768524 53 6", "%Y %W %w"),
        ("-25252734927768524 00 0", "%Y %U %w"),
    ] {
        assert!(explicit_utc(text, format).is_err(), "{text}");
    }
    assert!(explicit_utc("2026-W53-7", "%G-W%V-%u").is_ok());
    assert!(explicit_utc("2026 01 1", "%Y %U %w").is_ok());
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime")?;
    Ok(volas_core::datetime::Strptime::new_funded(format, &mut res)?
        .parse_funded(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res)?
        .expect("strict explicit parse yields an instant"))
}
