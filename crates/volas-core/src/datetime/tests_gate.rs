//! The instant-axis range gate and the unit / rounding arithmetic behind it.

use super::*;

const MAX: i64 = i64::MAX;
const MIN: i64 = i64::MIN + 1; // the first instant; i64::MIN is NaT
const DAY: i64 = 86_400 * NS_PER_SEC;

fn overflow<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(VolasError::Overflow(_)))
}

#[test]
fn gate_rejects_overflow_and_the_sentinel() {
    assert_eq!(instant(Some(MIN)).unwrap(), MIN);
    assert!(overflow(instant(None)));
    assert!(overflow(instant(Some(NAT))));
    assert!(overflow(instant_wide(MAX as i128 + 1)));
    assert_eq!(shift(MAX - 1, 1).unwrap(), MAX);
    assert!(overflow(shift(MAX, 1)));
    assert!(overflow(shift(MIN, -1))); // lands on NaT
    assert_eq!(span_ns(15, 60 * NS_PER_SEC).unwrap(), 900 * NS_PER_SEC);
    assert!(overflow(span_ns(106_752, DAY)));
}

#[test]
fn rounding_is_exact_at_the_range_edges() {
    use Rounding::*;
    assert_eq!(round_wall(MAX, &Tz::Naive, DAY, Floor).unwrap(), MAX - MAX % DAY);
    assert!(overflow(round_wall(MAX, &Tz::Naive, DAY, Ceil)));
    assert!(overflow(round_wall(MIN, &Tz::Naive, DAY, Floor)));
    assert_eq!(round_wall(DAY, &Tz::Naive, DAY, Ceil).unwrap(), DAY); // on the grid
    assert_eq!(round_wall(6 * 10_i64.pow(18), &Tz::Naive, 100_000 * DAY, HalfEven).unwrap(), 100_000 * DAY);
    // ties go to the even multiple of the WALL-clock grid
    assert_eq!(round_wall(5, &Tz::Naive, 10, HalfEven).unwrap(), 0);
    assert_eq!(round_wall(15, &Tz::Naive, 10, HalfEven).unwrap(), 20);
    assert_eq!(round_wall(14, &Tz::Naive, 10, HalfEven).unwrap(), 10);
    // +01:00: 00:30 local rounds to 00:00 local (23:00Z the day before)
    let h = 3_600 * NS_PER_SEC;
    assert_eq!(round_wall(-h / 2, &Tz::fixed(3_600).unwrap(), h, HalfEven).unwrap(), -h);
}

#[test]
fn numpy_units_scale_checked_and_exactly() {
    assert_eq!(datetime64_to_ns(2, "D", 1).unwrap(), 2 * DAY);
    assert_eq!(datetime64_to_ns(3, "s", 5).unwrap(), 15 * NS_PER_SEC);
    assert_eq!(datetime64_to_ns(2_000, "ps", 1).unwrap(), 2);
    assert!(matches!(datetime64_to_ns(1_001, "ps", 1), Err(VolasError::PrecisionLoss(_))));
    assert!(matches!(timedelta64_to_ns(1_001, "ps", 1), Err(VolasError::PrecisionLoss(_))));
    assert!(matches!(datetime64_to_ns(1, "eon", 1), Err(VolasError::Value(_))));
    assert!(overflow(datetime64_to_ns(200_000, "D", 1)));
    assert_eq!(datetime64_to_ns(54, "Y", 1).unwrap(), parse_ns("2024-01-01").unwrap());
    assert_eq!(datetime64_to_ns(-1, "M", 1).unwrap(), parse_ns("1969-12-01").unwrap());
    assert!(overflow(datetime64_to_ns(400, "Y", 1)));
    assert!(overflow(datetime64_to_ns(i64::MAX, "Y", 1))); // the year leaves i32
    assert_eq!(datetime64_to_ns(1, "ns", 1).unwrap(), 1);
    assert_eq!(datetime64_to_ns(1, "us", 1).unwrap(), 1_000);
    assert_eq!(timedelta64_to_ns(-3, "us", 1).unwrap(), -3_000);
    assert!(matches!(timedelta64_to_ns(NAT, "s", 1), Err(VolasError::Value(_))));
    assert!(matches!(timedelta64_to_ns(1, "M", 1), Err(VolasError::Value(_))));
    assert!(overflow(timedelta64_to_ns(106_752, "D", 1)));
}

#[test]
fn epochs_refuse_unknown_units_and_unrepresentable_values() {
    assert!(overflow(EpochUnit::Nanoseconds.integer_to_ns(i64::MIN)));
    assert!(overflow(EpochUnit::Seconds.integer_to_ns(10_000_000_000)));
    assert!(matches!(EpochUnit::parse("D"), Err(VolasError::Value(_))));
    assert!(overflow(epoch_float_to_ns(-(2f64.powi(63)), EpochUnit::Nanoseconds)));
    assert!(overflow(epoch_float_to_ns(2f64.powi(63), EpochUnit::Nanoseconds)));
    assert!(overflow(epoch_float_to_ns(f64::INFINITY, EpochUnit::Seconds)));
    assert!(overflow(epoch_float_to_ns(f64::NEG_INFINITY, EpochUnit::Seconds)));
    assert!(matches!(epoch_float_to_ns(f64::NAN, EpochUnit::Seconds), Err(VolasError::InvalidCastValue(_))));
}

#[test]
fn parse_is_exact_at_the_range_edges() {
    // the first instant round-trips through its own text (the whole second alone
    // is below the range; the fraction brings it back in)
    assert_eq!(parse_ns(&format_ns(MIN)).unwrap(), MIN);
    assert_eq!(parse_ns(&format_ns(MAX)).unwrap(), MAX);
    assert!(overflow(parse_ns("1677-09-21T00:12:43.145224192Z")));
    assert!(overflow(parse_ns("2262-04-11 23:47:16.854775808")));
    let minus8 = Tz::parse("-08:00").unwrap();
    assert!(overflow(parse_ns_in_tz("2262-04-11 23:00", &minus8)));
    // a wall clock past the range whose instant is inside it
    let plus8 = Tz::parse("+08:00").unwrap();
    assert_eq!(parse_ns_in_tz("2262-04-12 07:47:16.854775807", &plus8).unwrap(), MAX);
    let fmt = "%Y-%m-%d %H:%M%z";
    assert!(explicit_utc("2262-04-12 07:00+0800", fmt).is_ok());
    assert!(overflow(explicit_utc("2262-04-11 23:00-0800", fmt)));
    assert!(parse_ns("09:30").is_ok());
    assert!(matches!(parse_ns("nope"), Err(VolasError::Value(_))));
}

#[test]
fn civil_parts_never_wrap_at_the_edges() {
    let plus8 = Tz::parse("+08:00").unwrap();
    assert_eq!(plus8.civil_parts(MAX), (2262, 4, 12, 7, 47, 16));
    let minus8 = Tz::parse("-08:00").unwrap();
    assert_eq!(minus8.civil_parts(MIN).0, 1677);
}
#[test]
fn wall_rounding_rejects_a_zero_step() {
    assert!(matches!(round_wall(1, &Tz::Naive, 0, Rounding::Floor), Err(VolasError::Value(_))));
}

#[test]
fn wall_rounding_rejects_negative_steps() {
    for (ns, step, mode) in [(1, -10, Rounding::Ceil), (0, i64::MIN, Rounding::HalfEven)] {
        assert!(matches!(round_wall(ns, &Tz::Naive, step, mode), Err(VolasError::Value(_))));
    }
}

#[test]
fn wall_rounding_rejects_a_nonpositive_step() {
    assert!(matches!(round_wall(11, &Tz::Utc, 0, Rounding::Floor), Err(VolasError::Value(_))));
    assert_eq!(round_wall(11, &Tz::Utc, 10, Rounding::Floor).unwrap(), 10);
}

#[test]
fn round_trip() {
    let ns = parse_ns("2020-02-07 00:00:00").unwrap();
    assert_eq!(format_ns(ns), "2020-02-07 00:00:00");
    assert_eq!(parse_ns("2020-02-07").unwrap(), ns);
    assert!(parse_ns("not a date").is_err());
}

#[test]
fn offset_aware_strings_are_absolute() {
    assert_eq!(format_ns(parse_ns("2020-01-01T08:00:00+08:00").unwrap()), "2020-01-01 00:00:00");
    assert_eq!(format_ns(parse_ns("2020-01-01T00:00:00Z").unwrap()), "2020-01-01 00:00:00");
    assert_eq!(format_ns(parse_ns("2020-01-01 09:30:00 -05:00").unwrap()), "2020-01-01 14:30:00");
}

#[test]
fn naive_string_interpreted_in_tz() {
    let tz = Tz::parse("+08:00").unwrap();
    assert_eq!(format_ns(parse_ns_in_tz("2020-01-01 08:00:00", &tz).unwrap()), "2020-01-01 00:00:00");
    assert_eq!(format_ns(parse_ns_in_tz("2020-01-01T00:00:00Z", &tz).unwrap()), "2020-01-01 00:00:00");
}

#[test]
fn parse_ns_format_honors_every_field_or_errors() {
    let utc = |s: &str| parse_ns(&format!("2024-01-01 {s}")).unwrap();
    let fmt = |s, f| explicit_utc(s, f);
    assert_eq!(fmt("2024-01-01 08:00+0800", "%Y-%m-%d %H:%M%z").unwrap(), utc("00:00"));
    assert_eq!(fmt("2024-01-01 08:00+08:00", "%Y-%m-%d %H:%M%:z").unwrap(), utc("00:00"));
    assert_eq!(fmt("2024-01-01 09", "%Y-%m-%d %H").unwrap(), utc("09:00"));
    assert_eq!(fmt("2024-01-01", "%Y-%m-%d").unwrap(), utc("00:00"));
    assert_eq!(fmt("1704067200", "%s").unwrap(), utc("00:00"));
    let err = |s, f| explicit_utc(s, f).unwrap_err().to_string();
    assert!(err("2024-01-01 EST", "%Y-%m-%d %Z").contains("%Z"));
    assert!(err("nope", "%Y-%m-%d").contains("does not match"));
    assert_eq!(fmt("2024-01-01 30", "%Y-%m-%d %M").unwrap(), utc("00:30"));
    assert!(err("2300-01-01", "%Y-%m-%d").contains("outside"));
}

#[test]
fn epoch_units() {
    assert_eq!(format_ns(EpochUnit::Milliseconds.integer_to_ns(1_577_836_800_000).unwrap()), "2020-01-01 00:00:00");
    assert_eq!(EpochUnit::Seconds.integer_to_ns(1_577_836_800).unwrap(), 1_577_836_800_000_000_000);
    assert!(EpochUnit::parse("weeks").is_err());
}

#[test]
fn epoch_units_f64_preserves_fraction() {
    assert_eq!(epoch_float_to_ns(1_577_836_800.0, EpochUnit::Seconds).unwrap(), 1_577_836_800_000_000_000);
    assert_eq!(epoch_float_to_ns(1_577_836_800.5, EpochUnit::Seconds).unwrap(), 1_577_836_800_500_000_000);
    assert_eq!(epoch_float_to_ns(1.0, EpochUnit::Milliseconds).unwrap(), 1_000_000);
    assert_eq!(epoch_float_to_ns(1.0, EpochUnit::Microseconds).unwrap(), 1_000);
    assert_eq!(epoch_float_to_ns(1.0, EpochUnit::Nanoseconds).unwrap(), 1);
    assert!(EpochUnit::parse("weeks").is_err());
    assert!(epoch_float_to_ns(f64::NAN, EpochUnit::Seconds).is_err());
    assert!(epoch_float_to_ns(f64::INFINITY, EpochUnit::Seconds).is_err());
    assert!(epoch_float_to_ns(1e30, EpochUnit::Seconds).is_err());
}

#[test]
fn civil_parts_and_format_ns_tz() {
    assert_eq!(civil_parts(0), (1970, 1, 1, 0, 0, 0));
    assert_eq!(format_ns_tz(0, &crate::tz::Tz::Utc), format_ns(0));
    let ny = crate::tz::Tz::parse("America/New_York").unwrap();
    assert!(format_ns_tz(0, &ny).starts_with("1969"));
}

#[test]
fn offset_suffix_forms() {
    assert_eq!(offset_suffix_secs("2021-01-01T09:00:00+08:00"), Some(28800));
    assert_eq!(offset_suffix_secs("2021-01-01 09:00:00+08:00"), Some(28800));
    assert_eq!(offset_suffix_secs("2021-01-01T09:00:00+0800"), Some(28800));
    assert_eq!(offset_suffix_secs("2021-01-01 09:00:00"), None);
}

fn explicit_utc(text: &str, format: &str) -> crate::Result<i64> {
    let budget = crate::MemoryBudget::host_default();
    let ws = budget.workspace("strptime format tokens");
    Ok(crate::datetime::Strptime::new_in_budget(format, &ws)?
        .parse_in_budget(text, &crate::Tz::Utc, crate::DatetimeParseErrors::Raise, &budget)?
        .expect("strict explicit parse yields an instant"))
}
