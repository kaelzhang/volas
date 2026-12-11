//! Public entry points at the edges of their domain: a date at the end of the calendar.

use volas_core::datetime;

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
        assert!(datetime::parse_ns_format(text, format).is_err(), "{text}");
    }
    assert!(datetime::parse_ns_format("2026-W53-7", "%G-W%V-%u").is_ok());
    assert!(datetime::parse_ns_format("2026 01 1", "%Y %U %w").is_ok());
}
