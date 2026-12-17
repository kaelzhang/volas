//! Time frames and their period grid.

use volas_core::datetime::{format_ns, NAT, NS_PER_SEC, SECS_PER_DAY};
use volas_core::{DataFrame, Index, IndexKind, Result, Tz, VolasError};

use crate::agg::TimeError;

/// An OHLCV sampling period.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeFrame {
    /// 1-second period (`"1s"`).
    Sec1,
    /// 1-minute period (`"1m"`).
    Min1,
    /// 3-minute period (`"3m"`).
    Min3,
    /// 5-minute period (`"5m"`).
    Min5,
    /// 15-minute period (`"15m"`).
    Min15,
    /// 30-minute period (`"30m"`).
    Min30,
    /// 1-hour period (`"1h"`).
    Hour1,
    /// 2-hour period (`"2h"`).
    Hour2,
    /// 4-hour period (`"4h"`).
    Hour4,
    /// 6-hour period (`"6h"`).
    Hour6,
    /// 8-hour period (`"8h"`).
    Hour8,
    /// 12-hour period (`"12h"`).
    Hour12,
    /// 1-day calendar period (`"1d"`).
    Day1,
    /// 3-day calendar period (`"3d"`).
    Day3,
    /// 1-week Monday-anchored calendar period (`"1w"`).
    Week1,
    /// 1-month calendar period (`"1M"`).
    Month1,
    /// 1-year calendar period (`"1y"`).
    Year1,
}

const LABELS: &[(TimeFrame, &str, Option<&str>)] = &[
    (TimeFrame::Sec1, "1s", Some("1S")),
    (TimeFrame::Min1, "1m", None),
    (TimeFrame::Min3, "3m", None),
    (TimeFrame::Min5, "5m", None),
    (TimeFrame::Min15, "15m", None),
    (TimeFrame::Min30, "30m", None),
    (TimeFrame::Hour1, "1h", Some("1H")),
    (TimeFrame::Hour2, "2h", Some("2H")),
    (TimeFrame::Hour4, "4h", Some("4H")),
    (TimeFrame::Hour6, "6h", Some("6H")),
    (TimeFrame::Hour8, "8h", Some("8H")),
    (TimeFrame::Hour12, "12h", Some("12H")),
    (TimeFrame::Day1, "1d", Some("1D")),
    (TimeFrame::Day3, "3d", Some("3D")),
    (TimeFrame::Week1, "1w", Some("1W")),
    (TimeFrame::Month1, "1M", None),
    (TimeFrame::Year1, "1y", Some("1Y")),
];

impl TimeFrame {
    /// Parse a canonical time-frame label or its supported upper-case alias.
    pub fn from_label(label: &str) -> Result<Self> {
        LABELS.iter().find_map(|&(interval, canonical, alias)| {
            (label == canonical || alias == Some(label)).then_some(interval)
        }).ok_or_else(|| VolasError::Value(format!("\"{label}\" is an invalid time frame")))
    }

    /// The canonical label, e.g. `"5m"`.
    pub fn label(&self) -> &'static str {
        LABELS.iter().find_map(|&(interval, label, _)| (interval == *self).then_some(label))
            .expect("every time frame has a canonical label")
    }

    /// The UTC epoch-ns instant at which the period holding `ns` **starts** on
    /// `tz`'s local grid — at once the period's identity (two instants share a
    /// period iff their starts are equal) and its bar label (a bar is labelled with
    /// its grid period start, origin + n·delta, never its first raw timestamp).
    ///
    /// - **Sub-day** frames bucket by real instants on the local grid anchored at
    ///   local midnight (a 15-minute bar starts at :00/:15/:30/:45, multi-hour bars
    ///   at hours 0/k/2k…): a wall-clock hour that a DST fall-back repeats is two
    ///   periods with distinct start instants, and a grid point a spring-forward
    ///   gap skips is replaced by the instant ending the gap.
    /// - **Day-and-longer** frames follow the local civil calendar: Day1 starts at
    ///   local midnight, Day3 on the Unix-epoch-anchored 3-day grid, Week1 on
    ///   Monday, Month1 / Year1 on the calendar; a DST anomaly at that midnight
    ///   resolves to the day's earliest real instant. A day that
    ///   has begun is never reopened: where a fall-back sets the wall clock back
    ///   across midnight, the repeated stretch of the evening before belongs to the
    ///   new day, so period starts never decrease along increasing instants.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Overflow`] if the computed period start falls outside
    /// the `datetime64[ns]` range.
    pub fn period_start(&self, ns: i64, tz: &Tz) -> Result<i64> {
        self.period_cursor(tz).period_start(ns)
    }

    /// A borrowed interval cursor for ordered bulk bucketing.
    pub(crate) fn period_cursor(self, tz: &Tz) -> PeriodCursor<'_> {
        PeriodCursor { tf: self, zone: tz, cursor: tz.cursor() }
    }

    fn period_start_with(&self, ns: i64, tz: &Tz, cursor: &mut volas_core::tz::TzCursor<'_>) -> Result<i64> {
        use TimeFrame::*;
        if let Some(step) = self.sub_day_ns() {
            return cursor.floor_local_grid(ns, step).map_err(|_| self.out_of_range(ns));
        }
        // The zone's monotone calendar day: a fall-back across midnight never reopens
        // the day before, so consecutive instants never step back a period.
        let days = cursor.calendar_day(ns);
        let (y, mo, d) = volas_core::datetime::civil_from_days(match self {
            Day3 => days.div_euclid(3) * 3,
            // 1970-01-01 is a Thursday, so `+3` anchors week boundaries on Monday.
            Week1 => (days + 3).div_euclid(7) * 7 - 3,
            _ => days, // Day1, and the day inside its Month1 / Year1
        });
        let (mo, d) = match self {
            Month1 => (mo, 1),
            Year1 => (1, 1),
            _ => (mo, d),
        };
        // the civil date of an instant is a valid date: only the range can fail
        tz.day_start(y, mo, d).map_err(|_| self.out_of_range(ns))
    }

    /// The grid step of a sub-day frame in nanoseconds; `None` for the
    /// day-and-longer (calendar) frames.
    fn sub_day_ns(self) -> Option<i64> {
        match self.nominal_grid_seconds() {
            Some(secs) if secs < SECS_PER_DAY => Some(secs * NS_PER_SEC),
            _ => None,
        }
    }

    /// The `Overflow` error of a period whose start is not a datetime64[ns] instant.
    fn out_of_range(self, ns: i64) -> VolasError {
        VolasError::Overflow(format!(
            "the {} period holding {} starts outside the datetime64[ns] range \
             ({} .. {})",
            self.label(),
            format_ns(ns),
            format_ns(NAT + 1),
            format_ns(i64::MAX),
        ))
    }

    /// Whether this frame can be cleanly coarsened (aggregated) up to `dst` —
    /// i.e. every `dst` bucket boundary is also a boundary of `self`, so each
    /// `dst` bar is a whole number of `self` bars with none straddling.
    ///
    /// Sub-day frames nest by duration divisibility on the local grid anchored
    /// at midnight. Day and longer frames follow the local civil calendar.
    /// Sub-day and one-day bars nest into weeks, months, and years. Months nest
    /// into years. Weeks and epoch-anchored three-day bars can straddle a month
    /// or year boundary.
    pub fn can_coarsen(self, dst: TimeFrame) -> bool {
        use TimeFrame::*;
        if self == dst {
            return true;
        }
        let day_aligned = matches!(
            self,
            Sec1 | Min1
                | Min3
                | Min5
                | Min15
                | Min30
                | Hour1
                | Hour2
                | Hour4
                | Hour6
                | Hour8
                | Hour12
                | Day1
        );
        match dst {
            Year1 => self == Month1 || day_aligned,
            Month1 => day_aligned,
            Week1 => day_aligned,
            _ => match (self.nominal_grid_seconds(), dst.nominal_grid_seconds()) {
                (Some(s), Some(d)) => d > s && d % s == 0,
                _ => false,
            },
        }
    }

    /// The step on the local grid in seconds, days, weeks, months or years.
    /// Elapsed time between grid boundaries can vary across offset transitions.
    pub fn span(self) -> Span {
        use TimeFrame::*;
        match self {
            Sec1 => Span::Seconds(1),
            Min1 => Span::Seconds(60),
            Min3 => Span::Seconds(180),
            Min5 => Span::Seconds(300),
            Min15 => Span::Seconds(900),
            Min30 => Span::Seconds(1800),
            Hour1 => Span::Seconds(3600),
            Hour2 => Span::Seconds(7200),
            Hour4 => Span::Seconds(14400),
            Hour6 => Span::Seconds(21600),
            Hour8 => Span::Seconds(28800),
            Hour12 => Span::Seconds(43200),
            Day1 => Span::Days(1),
            Day3 => Span::Days(3),
            Week1 => Span::Weeks(1),
            Month1 => Span::Months(1),
            Year1 => Span::Years(1),
        }
    }

    /// Express the local grid step in seconds for frames through weeks.
    /// Months and years vary in the number of calendar days they span.
    fn nominal_grid_seconds(self) -> Option<i64> {
        match self.span() {
            Span::Seconds(s) => Some(s),
            Span::Days(k) => Some(k * SECS_PER_DAY),
            Span::Weeks(k) => Some(k * 7 * SECS_PER_DAY),
            Span::Months(_) | Span::Years(_) => None,
        }
    }
}

/// A [`TimeFrame`]'s length in its own unit (see [`TimeFrame::span`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Span {
    /// A sub-day frame: a nominal local-grid step of this many seconds.
    Seconds(i64),
    /// This many days.
    Days(i64),
    /// This many weeks.
    Weeks(i64),
    /// This many calendar months.
    Months(i64),
    /// This many calendar years.
    Years(i64),
}

/// Reuses the time-zone interval while bucketing ordered instants. The cursor
/// borrows the immutable snapshot held by the frame or open period.
pub(crate) struct PeriodCursor<'a> {
    tf: TimeFrame,
    zone: &'a Tz,
    cursor: volas_core::tz::TzCursor<'a>,
}

impl PeriodCursor<'_> {
    pub(crate) fn period_start(&mut self, ns: i64) -> Result<i64> {
        self.tf.period_start_with(ns, self.zone, &mut self.cursor)
    }
}

pub(crate) fn require_datetime<'a>(
    index: &'a Index,
    strict: bool,
    diagnostic: &'static str,
) -> Result<(&'a [i64], &'a Tz)> {
    let IndexKind::Datetime(labels, tz) = index.kind() else {
        return Err(VolasError::DType(diagnostic.into()));
    };
    if strict && !index.is_strict_datetime() {
        return Err(VolasError::Value(diagnostic.into()));
    }
    Ok((labels.as_slice(), tz))
}

pub(crate) fn check_labels(
    interval: TimeFrame, tz: &Tz, labels: &[i64],
) -> std::result::Result<Option<i64>, TimeError> {
    let mut cursor = interval.period_cursor(tz);
    for &ns in labels {
        if cursor.period_start(ns)? != ns {
            let label = volas_core::datetime::format_ns_offset(ns, tz);
            return Err(TimeError::LabelOffGrid { interval, label });
        }
    }
    Ok(labels.last().copied())
}

pub(crate) fn period_key(period: &DataFrame, tf: TimeFrame, tz: &Tz) -> Result<i64> {
    let (ts, _) = require_datetime(
        period.index(), false, "cumulation period must have a DatetimeIndex",
    )?;
    if ts.is_empty() {
        return Err(VolasError::Value("cumulation period has no bars".into()));
    }
    let mut cursor = tf.period_cursor(tz);
    let start_ns = cursor.period_start(ts[0])?;
    for &ns in &ts[1..] {
        if cursor.period_start(ns)? != start_ns {
            return Err(VolasError::Value(
                "cumulation period contains multiple periods".into(),
            ));
        }
    }
    Ok(start_ns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::datetime;

    /// `period_start` floors an off-grid instant to its grid origin + n·delta
    /// for every frame kind — a bar's label is its grid period start.
    #[test]
    fn period_start_floors_to_the_grid() {
        let ns = datetime::parse_ns("2024-05-22 13:47:23").unwrap(); // a Wednesday
        let start = |tf: TimeFrame| tf.period_start(ns, &Tz::Utc).unwrap();
        let at = |s: &str| datetime::parse_ns(s).unwrap();
        assert_eq!(start(TimeFrame::Sec1), at("2024-05-22 13:47:23"));
        assert_eq!(start(TimeFrame::Min1), at("2024-05-22 13:47:00"));
        assert_eq!(start(TimeFrame::Min3), at("2024-05-22 13:45:00"));
        assert_eq!(start(TimeFrame::Min5), at("2024-05-22 13:45:00"));
        assert_eq!(start(TimeFrame::Min15), at("2024-05-22 13:45:00"));
        assert_eq!(start(TimeFrame::Min30), at("2024-05-22 13:30:00"));
        assert_eq!(start(TimeFrame::Hour1), at("2024-05-22 13:00:00"));
        assert_eq!(start(TimeFrame::Hour2), at("2024-05-22 12:00:00"));
        assert_eq!(start(TimeFrame::Hour4), at("2024-05-22 12:00:00"));
        assert_eq!(start(TimeFrame::Hour6), at("2024-05-22 12:00:00"));
        assert_eq!(start(TimeFrame::Hour8), at("2024-05-22 08:00:00"));
        assert_eq!(start(TimeFrame::Hour12), at("2024-05-22 12:00:00"));
        assert_eq!(start(TimeFrame::Day1), at("2024-05-22 00:00:00"));
        // Day3 is epoch-anchored: day 19865 (2024-05-22) floors to 19863 (05-20).
        assert_eq!(start(TimeFrame::Day3), at("2024-05-20 00:00:00"));
        // Week1 anchors on Monday: 2024-05-22 is Wednesday -> Monday 05-20.
        assert_eq!(start(TimeFrame::Week1), at("2024-05-20 00:00:00"));
        assert_eq!(start(TimeFrame::Month1), at("2024-05-01 00:00:00"));
        assert_eq!(start(TimeFrame::Year1), at("2024-01-01 00:00:00"));
    }

    /// A fall-back across local midnight (St John's left 2009-11-01 00:01 for
    /// 2009-10-31 23:01) does not reopen the day, week, month or year before: period
    /// starts never decrease along increasing instants.
    #[test]
    fn day_and_longer_periods_never_step_back_across_a_midnight_fall_back() {
        let tz = Tz::parse("America/St_Johns").unwrap();
        let at = |s: &str| datetime::parse_ns(s).unwrap();
        let (oct31, nov1) = (at("2009-10-31T02:30:00Z"), at("2009-11-01T02:30:00Z"));
        for (instant, day) in [("2009-11-01T02:29:30Z", oct31), ("2009-11-01T02:30:30Z", nov1),
            ("2009-11-01T02:31:30Z", nov1), ("2009-11-01T03:29:30Z", nov1), ("2009-11-01T03:30:30Z", nov1)] {
            assert_eq!(TimeFrame::Day1.period_start(at(instant), &tz).unwrap(), day, "{instant}");
        }
        assert_eq!(TimeFrame::Month1.period_start(at("2009-11-01T02:31:30Z"), &tz).unwrap(), nov1);
        assert_eq!(TimeFrame::Month1.period_start(at("2009-11-01T02:29:30Z"), &tz).unwrap(), at("2009-10-01T02:30:00Z"));
        for tf in [TimeFrame::Day1, TimeFrame::Day3, TimeFrame::Week1, TimeFrame::Month1, TimeFrame::Year1] {
            let mut cursor = tf.period_cursor(&tz);
            let mut last = i64::MIN;
            for minute in 0..4 * 1440 {
                let ns = at("2009-10-30T00:00:00Z") + minute * 60_000_000_000;
                let start = cursor.period_start(ns).unwrap();
                assert!(last <= start && start <= ns, "{} at minute {minute}", tf.label());
                assert_eq!(start, tf.period_start(ns, &tz).unwrap());
                last = start;
            }
        }
    }

    /// In a named zone the grid is the LOCAL wall-clock (a Shanghai daily bar
    /// starts at 00:00 +08:00 = 16:00 UTC of the prior day); sub-day bars split a
    /// DST fold by real instants, day bars keep the civil day.
    #[test]
    fn period_start_uses_local_wall_clock_and_resolves_dst() {
        let sh = Tz::parse("Asia/Shanghai").unwrap();
        let ns = datetime::parse_ns("2024-05-22 03:30:00").unwrap(); // 11:30 in Shanghai
        assert_eq!(
            TimeFrame::Day1.period_start(ns, &sh).unwrap(),
            datetime::parse_ns("2024-05-21 16:00:00").unwrap() // 05-22 00:00 +08
        );
        // America/New_York 2024-11-03: 01:00-02:00 repeats (fold). Sub-day bars
        // follow real instants: the first 01:00 (EDT) starts at 05:00 UTC, the
        // repeated 01:00 (EST) is its own bar starting at 06:00 UTC.
        let ny = Tz::parse("America/New_York").unwrap();
        let in_fold = datetime::parse_ns("2024-11-03 05:30:00").unwrap(); // first 01:30 EDT
        assert_eq!(
            TimeFrame::Hour1.period_start(in_fold, &ny).unwrap(),
            datetime::parse_ns("2024-11-03 05:00:00").unwrap()
        );
        let repeated = datetime::parse_ns("2024-11-03 06:30:00").unwrap(); // second 01:30 EST
        assert_eq!(
            TimeFrame::Hour1.period_start(repeated, &ny).unwrap(),
            datetime::parse_ns("2024-11-03 06:00:00").unwrap()
        );
        // a day-and-longer bar stays one civil day across the fold
        assert_eq!(
            TimeFrame::Day1.period_start(repeated, &ny).unwrap(),
            TimeFrame::Day1.period_start(in_fold, &ny).unwrap()
        );
        // 2024-03-10: 02:00-03:00 EST does not exist (gap). A 02:xx-grid start is
        // unreachable from real timestamps, but a Day1 bar over the gap day still
        // starts at the (existing) local midnight.
        let gap_day = datetime::parse_ns("2024-03-10 12:00:00").unwrap();
        assert_eq!(
            TimeFrame::Day1.period_start(gap_day, &ny).unwrap(),
            datetime::parse_ns("2024-03-10 05:00:00").unwrap() // 00:00 EST
        );
        // América/São_Paulo 2018-11-04: midnight itself did not exist (the clock
        // sprang 00:00 -> 01:00). The daily bar's start resolves to the first
        // real instant of the day: 01:00 -02:00 = 03:00 UTC (the gap-probe path).
        let sp = Tz::parse("America/Sao_Paulo").unwrap();
        let mid_day = datetime::parse_ns("2018-11-04 15:00:00").unwrap();
        assert_eq!(
            TimeFrame::Day1.period_start(mid_day, &sp).unwrap(),
            datetime::parse_ns("2018-11-04 03:00:00").unwrap()
        );
    }

    #[test]
    fn labels_and_parse() {
        assert_eq!(TimeFrame::Min5.label(), "5m");
        assert_eq!(TimeFrame::Month1.label(), "1M");
        assert_eq!(TimeFrame::from_label("5m").unwrap(), TimeFrame::Min5);
        assert_eq!(TimeFrame::from_label("1M").unwrap(), TimeFrame::Month1);
        assert_eq!(TimeFrame::from_label("1H").unwrap(), TimeFrame::Hour1);
        assert!(TimeFrame::from_label("1").is_err());
    }

    /// Two instants share a period iff their period starts are equal.
    #[test]
    fn period_start_groups_same_5min_block() {
        let start = |t: &str| TimeFrame::Min5.period_start(datetime::parse_ns(t).unwrap(), &Tz::Utc).unwrap();
        assert_eq!(start("2020-01-01 00:00:00"), start("2020-01-01 00:04:59"));
        assert_ne!(start("2020-01-01 00:00:00"), start("2020-01-01 00:05:00"));
    }

    #[test]
    fn week_is_continuous_and_monday_anchored() {
        // 2024-01-29 is a Monday; the run Mon..Sun (2024-02-04) crosses Feb 1.
        let week = |t: &str| TimeFrame::Week1.period_start(datetime::parse_ns(t).unwrap(), &Tz::Utc).unwrap();
        // one continuous week, even across the month boundary
        assert_eq!(week("2024-01-29 00:00:00"), week("2024-02-04 23:59:59"));
        // boundaries land on Monday
        assert_ne!(week("2024-01-29 00:00:00"), week("2024-01-28 23:59:59"));
        assert_ne!(week("2024-01-29 00:00:00"), week("2024-02-05 00:00:00"));
    }

    #[test]
    fn day3_is_continuous_across_month_boundary() {
        // Each calendar day keeps the epoch-anchored 3-day period or starts the
        // next one 3 days later — never a month-reset jump at Feb 1.
        let day3 = |t: &str| TimeFrame::Day3.period_start(datetime::parse_ns(t).unwrap(), &Tz::Utc).unwrap();
        const THREE_DAYS: i64 = 3 * 86_400_000_000_000;
        let mut prev = day3("2024-01-28 00:00:00");
        for day in ["2024-01-29", "2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"] {
            let k = day3(&format!("{day} 00:00:00"));
            assert!(k == prev || k == prev + THREE_DAYS, "{day}: period {k}, prev {prev}");
            prev = k;
        }
    }

    /// A period whose start is not a datetime64[ns] instant is an `Overflow` error
    /// (never a panic): the first instants of the axis have no whole-second,
    /// 3-day, week, month or year start.
    #[test]
    fn period_start_outside_the_range_is_an_error() {
        let first = i64::MIN + 1; // 1677-09-21 00:12:43.145224193
        for tf in [TimeFrame::Sec1, TimeFrame::Day1, TimeFrame::Day3, TimeFrame::Week1,
                   TimeFrame::Month1, TimeFrame::Year1] {
            let err = tf.period_start(first, &Tz::Utc).unwrap_err();
            assert!(matches!(err, VolasError::Overflow(_)), "{tf:?}: {err}");
            assert!(err.to_string().contains(&format!("the {} period holding", tf.label())), "{err}");
            assert!(err.to_string().contains(
                "1677-09-21 00:12:43.145224193 .. 2262-04-11 23:47:16.854775807"
            ), "{err}");
        }
        let ny = Tz::parse("America/New_York").unwrap();
        assert!(TimeFrame::Hour1.period_start(first, &ny).is_err());
        // the last instant still has a representable start
        assert!(TimeFrame::Year1.period_start(i64::MAX, &Tz::Utc).is_ok());
    }

    #[test]
    fn local_calendar_boundaries_align_with_sub_day_buckets() {
        let tz = Tz::parse("+08:00").unwrap();
        let midnight = volas_core::datetime::parse_ns("2024-01-31 16:00:00").unwrap();
        let hour_before = midnight - 3_600_000_000_000;
        for tf in [TimeFrame::Min5, TimeFrame::Day1, TimeFrame::Month1] {
            assert_eq!(tf.period_start(midnight, &tz).unwrap(), midnight);
            assert!(tf.period_start(hour_before, &tz).unwrap() < midnight);
        }
        assert!(TimeFrame::Min5.can_coarsen(TimeFrame::Day1));
        assert!(TimeFrame::Day1.can_coarsen(TimeFrame::Month1));
        assert!(!TimeFrame::Week1.can_coarsen(TimeFrame::Month1));
    }

    #[test]
    fn can_coarsen_truth_table() {
        use TimeFrame::*;
        for (s, d) in [
            (Min5, Min5), // identity (= copy)
            // each source grid tiles the destination local grid
            (Sec1, Min1),
            (Min1, Min5),
            (Min30, Hour1),
            (Hour2, Hour6),
            (Hour8, Day1),
            (Min5, Min15),
            (Min15, Hour1),
            (Min5, Hour1),
            (Hour1, Hour4),
            (Hour4, Hour12),
            (Hour1, Day1),
            (Day1, Day3),
            (Hour12, Day3),
            (Day1, Week1),
            (Min5, Week1),
            (Day1, Month1),
            (Hour1, Month1),
            (Month1, Year1),
            (Day1, Year1),
        ] {
            assert!(s.can_coarsen(d), "{s:?} -> {d:?} should be valid");
        }
        for (s, d) in [
            (Min3, Min5),
            (Hour4, Hour6),
            (Day3, Week1),
            (Week1, Month1),
            (Week1, Year1),
            (Day3, Month1),
            (Day3, Year1),
            (Day1, Hour1), // refining, not coarsening
            (Week1, Day1),
            (Month1, Day1),
        ] {
            assert!(!s.can_coarsen(d), "{s:?} -> {d:?} should be invalid");
        }
    }

    const ALL: [TimeFrame; 17] = [
        TimeFrame::Sec1,
        TimeFrame::Min1,
        TimeFrame::Min3,
        TimeFrame::Min5,
        TimeFrame::Min15,
        TimeFrame::Min30,
        TimeFrame::Hour1,
        TimeFrame::Hour2,
        TimeFrame::Hour4,
        TimeFrame::Hour6,
        TimeFrame::Hour8,
        TimeFrame::Hour12,
        TimeFrame::Day1,
        TimeFrame::Day3,
        TimeFrame::Week1,
        TimeFrame::Month1,
        TimeFrame::Year1,
    ];

    #[test]
    fn label_roundtrips_for_every_frame() {
        for tf in ALL {
            assert_eq!(TimeFrame::from_label(tf.label()).unwrap(), tf);
        }
        // Upper-case aliases also parse.
        use TimeFrame::*;
        for (alias, expected) in [
            ("1S", Sec1), ("2H", Hour2), ("4H", Hour4), ("6H", Hour6),
            ("8H", Hour8), ("12H", Hour12), ("3D", Day3), ("1W", Week1), ("1Y", Year1),
        ] {
            assert_eq!(TimeFrame::from_label(alias).unwrap(), expected);
        }
    }

    #[test]
    fn period_start_covers_every_frame() {
        // Every frame's start is at or before the instant, inside its period, and
        // is its own period's start.
        let ns = datetime::parse_ns("2021-07-19 22:47:53").unwrap();
        for tf in ALL {
            let start = tf.period_start(ns, &Tz::Utc).unwrap();
            assert!(start <= ns, "{tf:?}");
            assert_eq!(tf.period_start(start, &Tz::Utc).unwrap(), start, "{tf:?}");
        }
    }

    #[test]
    fn four_hour_local_grid_shortens_at_the_spring_forward_transition() {
        let zone = Tz::parse("America/New_York").unwrap();
        let frame = TimeFrame::Hour4;
        let midnight_utc = 1_710_046_800_000_000_000;
        let four_am_utc = 1_710_057_600_000_000_000;
        assert_eq!(frame.span(), Span::Seconds(14_400));
        assert_eq!(frame.period_start(four_am_utc - 1, &zone).unwrap(), midnight_utc);
        assert_eq!(frame.period_start(four_am_utc, &zone).unwrap(), four_am_utc);
        assert_eq!(four_am_utc - midnight_utc, 10_800_000_000_000);
    }

    #[test]
    fn span_reports_local_seconds_below_a_day_and_calendar_units_above() {
        use TimeFrame::*;
        let seconds = [
            (Sec1, 1), (Min1, 60), (Min3, 180), (Min5, 300), (Min15, 900), (Min30, 1800),
            (Hour1, 3600), (Hour2, 7200), (Hour4, 14400), (Hour6, 21600), (Hour8, 28800),
            (Hour12, 43200),
        ];
        for (tf, s) in seconds {
            assert_eq!(tf.span(), Span::Seconds(s), "{tf:?}");
            assert!(s < 86400);
        }
        assert_eq!(Day1.span(), Span::Days(1));
        assert_eq!(Day3.span(), Span::Days(3));
        assert_eq!(Week1.span(), Span::Weeks(1));
        assert_eq!(Month1.span(), Span::Months(1));
        assert_eq!(Year1.span(), Span::Years(1));
        assert_eq!(seconds.len() + 5, ALL.len());
    }
}
