use super::*;

#[test]
fn parse_forms() {
    assert_eq!(Tz::Naive.zone_name_at(0), "");
    assert!(Tz::parse("").is_err()); // empty spec is an error, never silent
    assert_eq!(Tz::parse("UTC").unwrap(), Tz::Utc);
    assert_eq!(Tz::parse("+00:00").unwrap(), Tz::Utc);
    assert_eq!(Tz::parse("+08:00").unwrap(), Tz::Offset(28800));
    assert_eq!(Tz::parse("+0800").unwrap(), Tz::Offset(28800));
    assert_eq!(Tz::parse("+8").unwrap(), Tz::Offset(28800));
    assert_eq!(Tz::parse("-05:00").unwrap(), Tz::Offset(-18000));
    assert!(matches!(
        Tz::parse("America/New_York").unwrap(),
        Tz::Named(_)
    ));
    assert!(Tz::parse("Not/AZone").is_err());
}

#[test]
fn offset_round_trip() {
    // 2020-01-01 08:00:00+08:00 == 2020-01-01 00:00:00 UTC
    let tz = Tz::parse("+08:00").unwrap();
    let utc_ns = tz.wall_to_utc_ns(2020, 1, 1, 8, 0, 0).unwrap();
    assert_eq!(crate::datetime::format_ns(utc_ns), "2020-01-01 00:00:00");
    // and rendering that instant back in +08:00 shows the wall clock
    assert_eq!(tz.civil_parts(utc_ns), (2020, 1, 1, 8, 0, 0));
    assert_eq!(tz.name(), "+08:00");
}

#[test]
fn named_zone_dst() {
    let ny = Tz::parse("America/New_York").unwrap();
    // Winter: EST = UTC-5. 2021-01-01 12:00 NY -> 17:00 UTC.
    let w = ny.wall_to_utc_ns(2021, 1, 1, 12, 0, 0).unwrap();
    assert_eq!(crate::datetime::format_ns(w), "2021-01-01 17:00:00");
    // Summer: EDT = UTC-4. 2021-07-01 12:00 NY -> 16:00 UTC.
    let s = ny.wall_to_utc_ns(2021, 7, 1, 12, 0, 0).unwrap();
    assert_eq!(crate::datetime::format_ns(s), "2021-07-01 16:00:00");
    // round-trip rendering
    assert_eq!(ny.civil_parts(w), (2021, 1, 1, 12, 0, 0));
    assert_eq!(ny.civil_parts(s), (2021, 7, 1, 12, 0, 0));
}

#[test]
fn offset_and_dst_at_instant() {
    // fixed offsets: constant offset, zero DST; named zones answer per instant.
    let fixed = Tz::parse("+08:00").unwrap();
    assert_eq!(fixed.offset_secs_at(0), 28800);
    assert_eq!(fixed.dst_secs_at(0), 0);
    assert_eq!(Tz::Utc.offset_secs_at(0), 0);
    let ny = Tz::parse("America/New_York").unwrap();
    let summer = ny.wall_to_utc_ns(2021, 7, 1, 12, 0, 0).unwrap();
    assert_eq!(ny.offset_secs_at(summer), -4 * 3600);   // EDT
    assert_eq!(ny.dst_secs_at(summer), 3600);           // one DST hour
    // from the transition data: a southern summer, a 30-minute DST, Dublin's
    // negative winter DST
    let jan = |zone: &str| {
        let tz = Tz::parse(zone).unwrap();
        tz.dst_secs_at(tz.wall_to_utc_ns(2024, 1, 15, 12, 0, 0).unwrap())
    };
    assert_eq!(jan("Australia/Sydney"), 3600);
    assert_eq!(jan("Australia/Lord_Howe"), 1800);
    let dublin = super::tests_tzif::negative_dst_zone();
    assert_eq!(dublin.dst_secs_at(crate::datetime::parse_ns("2024-01-15 12:00:00").unwrap()), -3600);
}

#[test]
fn period_start_in_a_gap_is_the_transition_instant() {
    let at = |s: &str| crate::datetime::parse_ns(s).unwrap();
    let wall = |s: &str| crate::datetime::Civil::from_epoch_ns(crate::datetime::parse_ns(s).unwrap());
    // Monrovia: -00:44:30 -> UTC at 1972-01-07 00:00 local (a 44:30 gap)
    let monrovia = Tz::parse("Africa/Monrovia").unwrap();
    assert_eq!(monrovia.localize_earliest(wall("1972-01-07 00:00:00")).unwrap(), at("1972-01-07 00:44:30"));
    let ny = Tz::parse("America/New_York").unwrap();
    assert_eq!(ny.localize_earliest(wall("2024-03-10 02:30:00")).unwrap(), at("2024-03-10 07:00:00"));
    // a fold takes the first occurrence; a fixed zone is plain localization
    assert_eq!(ny.localize_earliest(wall("2024-11-03 01:30:00")).unwrap(), at("2024-11-03 05:30:00"));
    assert_eq!(Tz::Utc.localize_earliest(wall("2024-11-03 01:30:00")).unwrap(), at("2024-11-03 01:30:00"));
    // a start before the instant range is an Overflow error, not a panic
    assert!(matches!(Tz::Utc.day_start(1677, 9, 21), Err(VolasError::Overflow(_))));
    // the day start of a gap midnight (São Paulo 2018-11-04 sprang 00:00 -> 01:00)
    let sp = Tz::parse("America/Sao_Paulo").unwrap();
    assert_eq!(sp.day_start(2018, 11, 4).unwrap(), at("2018-11-04 03:00:00"));
    for (y, m, d) in [(2024, 2, 30), (2024, 13, 1), (2024, -1, 1), (1 << 40, 1, 1)] {
        assert!(matches!(Tz::Utc.day_start(y, m, d), Err(VolasError::Value(_))), "{y}-{m}-{d}");
    }
}

/// Sub-day periods follow real instants on the local grid: a fall-back
/// repeated hour starts two periods, a skipped grid point is replaced by the
/// gap's end, and a fold that is not on the grid stays inside one period.
#[test]
fn floor_local_grid_follows_real_instants() {
    let at = |s: &str| crate::datetime::parse_ns(s).unwrap();
    const MIN: i64 = 60_000_000_000;
    let ny = Tz::parse("America/New_York").unwrap();
    // 2026-11-01: 01:00-02:00 repeats (EDT 05:00Z-06:00Z, then EST 06:00Z-07:00Z)
    let h = |s: &str| ny.floor_local_grid(at(s), 60 * MIN).unwrap();
    assert_eq!(h("2026-11-01 04:59:59"), at("2026-11-01 04:00:00")); // 00:00 EDT
    assert_eq!(h("2026-11-01 05:30:00"), at("2026-11-01 05:00:00")); // first 01:00
    assert_eq!(h("2026-11-01 06:30:00"), at("2026-11-01 06:00:00")); // second 01:00
    assert_eq!(h("2026-11-01 07:00:00"), at("2026-11-01 07:00:00")); // 02:00 EST
    // a 2h grid has no point inside the fold: 00:00-02:00 is one 3-hour period
    let h2 = |s: &str| ny.floor_local_grid(at(s), 120 * MIN).unwrap();
    assert_eq!(h2("2026-11-01 06:30:00"), at("2026-11-01 04:00:00"));
    // 2026-03-08: 02:00 EST springs to 03:00 EDT at 07:00Z
    assert_eq!(h("2026-03-08 06:59:59"), at("2026-03-08 06:00:00")); // 01:00 EST
    assert_eq!(h("2026-03-08 07:30:00"), at("2026-03-08 07:00:00")); // 03:00 EDT
    // the 2h grid point 02:00 is skipped: its period starts where the gap ends
    assert_eq!(h2("2026-03-08 07:30:00"), at("2026-03-08 07:00:00"));
    // Lord Howe (30-minute DST). 2025-10-05: 02:00 +10:30 springs to 02:30 +11
    // (15:30Z): the 1h period of 02:00 starts at the gap's end
    let lh = Tz::parse("Australia/Lord_Howe").unwrap();
    let lh1 = |s: &str| lh.floor_local_grid(at(s), 60 * MIN).unwrap();
    assert_eq!(lh1("2025-10-04 15:40:00"), at("2025-10-04 15:30:00"));
    // 2025-04-06: 02:00 +11 falls back to 01:30 +10:30 (15:00Z): 01:00 is not
    // repeated, so the repeated half hour stays in the period of 01:00 +11
    assert_eq!(lh1("2025-04-05 15:10:00"), at("2025-04-05 14:00:00"));
    assert_eq!(lh1("2025-04-05 15:30:00"), at("2025-04-05 15:30:00")); // 02:00 +10:30
    // fixed zones are arithmetic; a start before the range is an Overflow error
    let sh = Tz::parse("+08:00").unwrap();
    assert_eq!(sh.floor_local_grid(at("2024-05-22 03:47:00"), 15 * MIN).unwrap(), at("2024-05-22 03:45:00"));
    assert!(matches!(
        Tz::Utc.floor_local_grid(i64::MIN + 1, 1_000_000_000),
        Err(VolasError::Overflow(_))
    ));
    assert!(matches!(
        ny.floor_local_grid(i64::MIN + 1, 60 * MIN),
        Err(VolasError::Overflow(_))
    ));
}

#[test]
fn localize_keeps_the_fraction_and_names_dst_anomalies() {
    let ny = Tz::parse("America/New_York").unwrap();
    let wall = |s: &str| crate::datetime::parse_ns(s).unwrap();
    // a naive axis value re-read as a NY wall clock keeps its nanoseconds
    let ns = ny.localize_from(wall("2021-01-04 09:30:00.123456789"), &Tz::Naive).unwrap();
    assert_eq!(ns, wall("2021-01-04 14:30:00.123456789"));
    let gap = ny.localize_from(wall("2020-03-08 02:30:00"), &Tz::Naive).unwrap_err();
    assert!(gap.to_string().contains("DST gap"));
    let fold = ny.localize_from(wall("2020-11-01 01:30:00"), &Tz::Naive).unwrap_err();
    assert!(fold.to_string().contains("DST fold"));
}

#[test]
fn replace_civil_checks_every_field() {
    let utc = Tz::Utc;
    let t = crate::datetime::parse_ns("2024-01-31 10:00:00.5").unwrap();
    let none = [None; 6];
    let mut f = none;
    f[3] = Some(11);
    assert_eq!(
        utc.replace_civil(t, f).unwrap(),
        crate::datetime::parse_ns("2024-01-31 11:00:00.5").unwrap()
    );
    let mut f = none;
    f[0] = Some(2024 + (1 << 32));
    assert!(matches!(utc.replace_civil(t, f), Err(VolasError::Value(_))));
    let mut f = none;
    f[1] = Some(-1);
    assert!(matches!(utc.replace_civil(t, f), Err(VolasError::Value(_))));
    let mut f = none;
    f[1] = Some(2); // Feb 31
    assert!(matches!(utc.replace_civil(t, f), Err(VolasError::Value(_))));
    let mut f = none;
    f[0] = Some(2262);
    f[1] = Some(4);
    f[2] = Some(12);
    assert!(matches!(utc.replace_civil(t, f), Err(VolasError::Overflow(_))));
}

#[test]
fn fixed_offsets_are_available_only_for_fixed_zones() {
    let ny = Tz::parse("America/New_York").unwrap();
    assert_eq!(ny.fixed_offset_secs(), None); // a named zone has no fixed offset
    assert_eq!(Tz::Naive.fixed_offset_secs(), Some(0));
    assert_eq!(Tz::parse("-05:00").unwrap().fixed_offset_secs(), Some(-18_000));
}

#[test]
fn a_named_zone_rejects_ambiguous_and_nonexistent_wall_times() {
    let ny = Tz::parse("America/New_York").unwrap();
    // DST fall-back (01:30 on 2020-11-01) is ambiguous -> rejected (
    // symmetric with the gap); the spring-forward gap (02:30 on 2020-03-08)
    // does not exist -> None.
    assert!(ny.wall_to_utc_ns(2020, 11, 1, 1, 30, 0).is_none());
    assert!(ny.wall_to_utc_ns(2020, 3, 8, 2, 30, 0).is_none());
}

#[test]
fn utc_and_naive_zones_have_distinct_awareness_and_names() {
    assert_eq!(Tz::Utc.name(), "UTC");
    assert!(!Tz::Naive.is_aware());
    assert!(Tz::Utc.is_aware());
    assert_eq!(Tz::Naive.name(), "naive");
}

#[test]
fn offset_parser_rejects_three_digits_and_hours_outside_a_day() {
    assert!(Tz::parse("+123").is_err());
    assert!(Tz::parse("+25:00").is_err());
}

/// A partial date text names its period; anything else names no period.
#[test]
fn a_partial_date_text_names_its_period() {
    let ns = |s: &str| crate::datetime::parse_ns(s).unwrap();
    let period = |t: &str| Tz::Utc.period_of_text(t, crate::PeriodGranularity::Second).unwrap();
    assert_eq!(period("2024"), Some((ns("2024-01-01 00:00:00"), ns("2025-01-01 00:00:00"))));
    assert_eq!(period("2024-12"), Some((ns("2024-12-01 00:00:00"), ns("2025-01-01 00:00:00"))));
    assert_eq!(period("2024-02-29"), Some((ns("2024-02-29 00:00:00"), ns("2024-03-01 00:00:00"))));
    assert_eq!(period("2024-02-29T23"), Some((ns("2024-02-29 23:00:00"), ns("2024-03-01 00:00:00"))));
    assert_eq!(period("2024-02-29 23:59"), Some((ns("2024-02-29 23:59:00"), ns("2024-03-01 00:00:00"))));
    assert_eq!(period("2024-02-29 23:59:59"), Some((ns("2024-02-29 23:59:59"), ns("2024-03-01 00:00:00"))));
    for t in ["2024-02 10", "2024-01-02 10:00:00:00", "2024-13", "24-01", "2024-01-02 10:00:00.5", "x",
        "2024-01-02-03", "2024-01-02-03-04", "2024-01-02-03 10"] {
        assert_eq!(period(t), None, "{t}");
    }
    // A period with an anomalous wall-clock start reports the reason; a day still starts.
    let ny = Tz::parse("America/New_York").unwrap();
    assert!(ny.period_of_text("2024-03-10 02:30", crate::PeriodGranularity::Second).unwrap_err().to_string().contains("DST gap"));
    assert!(ny.period_of_text("2024-11-03 01:30", crate::PeriodGranularity::Second).unwrap_err().to_string().contains("DST fold"));
    assert!(ny.period_of_text("2024-03-10", crate::PeriodGranularity::Second).unwrap().is_some());
}

#[test]
fn a_partial_date_reports_either_endpoint_overflow() {
    let utc = Tz::Utc;
    for text in ["1677-09-21 00:12:43", "2262-04-11 23:47:16"] {
        assert!(matches!(utc.period_of_text(text, crate::PeriodGranularity::Second), Err(VolasError::Overflow(_))), "{text}");
        assert_eq!(utc.period_of_text(text, crate::PeriodGranularity::YearMonth).unwrap(), None);
    }
}

/// The calendar day of an instant never runs backwards: a fall-back across midnight
/// keeps the repeated stretch in the day that had begun.
#[test]
fn the_calendar_day_never_decreases_across_a_midnight_fall_back() {
    let ns = |s: &str| crate::datetime::parse_ns(s).unwrap();
    let day = |s: &str| crate::datetime::days_from_civil(s[..4].parse().unwrap(), s[5..7].parse().unwrap(), s[8..10].parse().unwrap());
    // St John's left 2009-11-01 00:01 NDT (-02:30) for 2009-10-31 23:01 NST (-03:30) at 02:31Z
    let st_johns = Tz::parse("America/St_Johns").unwrap();
    let mut cursor = st_johns.cursor();
    for (instant, date) in [("2009-11-01T02:29:59Z", "2009-10-31"), ("2009-11-01T02:30:00Z", "2009-11-01"),
        ("2009-11-01T02:30:59Z", "2009-11-01"), ("2009-11-01T02:31:00Z", "2009-11-01"),
        ("2009-11-01T03:29:59Z", "2009-11-01"), ("2009-11-01T03:30:00Z", "2009-11-01"),
        ("2009-11-02T03:29:59Z", "2009-11-01"), ("2009-11-02T03:30:00Z", "2009-11-02")] {
        assert_eq!(cursor.calendar_day(ns(instant)), day(date), "{instant}");
        assert_eq!(st_johns.cursor().calendar_day(ns(instant)), day(date), "{instant} (fresh cursor)");
    }
    // the wall clock itself does read the evening before again
    assert_eq!(st_johns.civil(ns("2009-11-01T02:31:30Z")).day(), 31);
    // an ordinary fall-back, a fixed offset and the instants before any transition are civil
    let ny = Tz::parse("America/New_York").unwrap();
    for instant in ["2024-11-03T05:30:00Z", "2024-11-03T06:30:00Z", "2024-11-04T04:59:59Z"] {
        assert_eq!(ny.cursor().calendar_day(ns(instant)), day("2024-11-03"), "{instant}");
    }
    let first = ny.civil(i64::MIN + 1);
    assert_eq!(ny.cursor().calendar_day(i64::MIN + 1), crate::datetime::days_from_civil(first.year(), first.month(), first.day()));
    assert_eq!(Tz::Offset(-3600).cursor().calendar_day(ns("2024-01-01T00:30:00Z")), day("2023-12-31"));
    assert_eq!(Tz::Utc.cursor().calendar_day(-1), -1);
    // monotone over every minute around the transition, in either cursor order
    let mut last = i64::MIN;
    for minute in 0..3 * 1440 {
        let at = ns("2009-10-31T00:00:00Z") + minute * 60_000_000_000;
        let today = cursor.calendar_day(at);
        assert!(today >= last && today - st_johns.cursor().calendar_day(at) == 0);
        last = today;
    }
}
