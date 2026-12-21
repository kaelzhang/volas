//! One owner for time-zone rules: immutable TZif bytes compiled into UTC and
//! local-wall interval indexes. Storage remains UTC epoch-nanoseconds; a zone
//! governs localization, calendar fields, rendering and time-frame boundaries.

use std::sync::Arc;
use std::fmt;
use crate::datetime::{self, Civil};
use crate::error::{Result, VolasError};

mod cursor;
pub mod database;
mod posix;
mod rules;
mod tzif;
pub use cursor::TzCursor;
pub use database::{read_zone_file, ZoneReadError};
pub use rules::ZoneRules;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_rules;
#[cfg(test)]
pub(crate) mod tests_tzif;

/// Maximum permitted absolute UTC offset in seconds (`|offset| < 86_400`).
pub const MAX_ABS_OFFSET_SECS: i32 = 86_399;

/// A wall-clock interpretation of the instant axis. Named zones share immutable
/// rules, so existing values keep their snapshot when the data source changes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Tz {
    /// An unanchored wall clock, eligible for `tz_localize`.
    #[default]
    Naive,
    /// UTC, an anchored zero-offset axis.
    Utc,
    /// A fixed number of seconds east of UTC.
    Offset(i32),
    /// A named IANA zone and its exact TZif snapshot.
    Named(Arc<ZoneRules>),
}

pub(crate) enum LocalWallFailure {
    Ambiguous(i128),
    Missing(i128),
}

impl LocalWallFailure {
    pub(crate) fn diagnostic(self, tz: &Tz) -> VolasError {
        let (wall_ns, reason, anomaly) = match self {
            Self::Ambiguous(wall_ns) => (wall_ns, "is ambiguous", "fold"),
            Self::Missing(wall_ns) => (wall_ns, "does not exist", "gap"),
        };
        let wall = Civil::from_epoch_seconds(
            wall_ns.div_euclid(1_000_000_000) as i64,
            wall_ns.rem_euclid(1_000_000_000) as u32,
        );
        VolasError::Value(format!("wall clock {wall} {reason} in {} (a DST {anomaly})", tz.name()))
    }
}

impl Tz {
    /// Datetime columns carry UTC instants; only an index owns a named zone.
    pub const DATETIME_COLUMN: Tz = Tz::Utc;

    /// Resolve a zone for Rust-only use: numeric offset, UTC, or an exact-case
    /// canonical key in an OS zoneinfo directory (`TZDIR` when set). Each named
    /// key keeps its first successful load for the process; later calls share
    /// those rules without reading files.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `s` is empty, an invalid offset, an unknown/invalid
    /// IANA timezone name, or if loading zoneinfo data fails.
    pub fn parse(s: &str) -> Result<Tz> {
        let s = s.trim();
        if let Some(fixed) = Self::parse_fixed(s) { return fixed; }
        database::load(s)
    }

    /// Canonicalize a timezone name (`"UTC"`, normalized fixed offset, or validated IANA key).
    pub fn canonicalize(name: &str) -> Result<String> {
        let s = name.trim();
        if let Some(fixed) = Self::parse_fixed(s) {
            return fixed.map(|tz| tz.name());
        }
        if !database::valid_key(s) {
            return Err(VolasError::Value(format!("invalid timezone key {s:?}")));
        }
        Ok(s.to_string())
    }

    /// Parse a fixed-zone specification, returning `None` for a named key.
    #[doc(hidden)]
    pub fn parse_fixed(s: &str) -> Option<Result<Tz>> {
        let s = s.trim();
        if s.is_empty() {
            return Some(Err(VolasError::Value(
                "empty timezone — pass an IANA name, an offset like \"+08:00\", or \"UTC\"".into(),
            )));
        }
        if s.eq_ignore_ascii_case("utc") || s == "Z" { return Some(Ok(Tz::Utc)); }
        if s.starts_with(['+', '-']) {
            return Some(parse_offset_seconds(s).ok_or_else(|| VolasError::Value(format!(
                "invalid UTC offset {s:?} (use ±HH, ±HHMM[SS] or ±HH:MM[:SS], hours < 24)"
            ))).and_then(Self::fixed));
        }
        None
    }

    /// Load caller-supplied TZif v1–v4 bytes. Source and version describe the
    /// adapter's selected data; rules and byte identity belong to this owner.
    /// Each call compiles independent rules; clone the result to share them.
    #[doc(hidden)]
    pub fn from_tzif(key: &str, bytes: Vec<u8>, source: String, version: Option<String>) -> Result<Tz> {
        if !database::valid_key(key) {
            return Err(VolasError::Value(format!("invalid timezone key {key:?}")));
        }
        rules::ZoneRules::load(key, bytes, source, version).map(Tz::Named)
    }

    pub(crate) fn from_record_rules(
        key: &str, bytes: &[u8], source: &str, release: Option<&str>, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Tz> {
        if !database::valid_key(key) {
            return Err(VolasError::Value(format!("invalid timezone key {key:?}")));
        }
        ZoneRules::load_in_budget(key, bytes, source, release, scope).map(Tz::Named)
    }


    /// Construct a fixed zone; zero is UTC and offsets must be under a day.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `secs.unsigned_abs() >= 86_400`.
    pub fn fixed(secs: i32) -> Result<Tz> {
        match secs {
            0 => Ok(Tz::Utc),
            s if s.unsigned_abs() <= MAX_ABS_OFFSET_SECS as u32 => Ok(Tz::Offset(s)),
            s => Err(VolasError::Value(format!("a UTC offset of {s} s is not under a day"))),
        }
    }

    #[doc(hidden)]
    pub fn fixed_offset_secs(&self) -> Option<i32> {
        match self {
            Tz::Naive | Tz::Utc => Some(0),
            Tz::Offset(s) => Some(*s),
            Tz::Named(_) => None,
        }
    }

    /// Reuse an interval position across ordered bulk queries.
    #[doc(hidden)]
    pub fn cursor(&self) -> TzCursor<'_> { TzCursor::new(self) }

    /// Decompose one real instant in this zone once for every calendar field.
    #[doc(hidden)]
    pub fn civil(&self, ns: i64) -> Civil {
        self.wall(ns)
    }

    #[doc(hidden)]
    pub fn civil_parts(&self, ns: i64) -> (i64, i64, i64, i64, i64, i64) {
        let c = self.civil(ns);
        (c.year(), c.month(), c.day(), c.hour(), c.minute(), c.second())
    }

    /// Civil arithmetic remains wider than the nanosecond instant axis, so
    /// adding an offset at either axis endpoint cannot wrap.
    #[doc(hidden)]
    pub fn wall(&self, ns: i64) -> Civil {
        Civil::from_epoch_seconds(ns.div_euclid(1_000_000_000) + self.offset_secs_at(ns) as i64,
            ns.rem_euclid(1_000_000_000) as u32)
    }

    /// The unique instant of a wall clock; reject both a gap and a fold.
    #[doc(hidden)]
    pub fn localize(&self, wall: Civil) -> Result<i64> {
        self.localize_text_floor(wall, 0).and_then(datetime::instant_wide)
    }

    /// Text ingress may normalize a parsed leap second after resolving the
    /// preceding civil second. Return the wide floor for text positioning.
    pub(crate) fn localize_text_floor(&self, wall: Civil, carry_ns: i64) -> Result<i128> {
        self.classify_text_floor(wall, carry_ns).map_err(|failure| failure.diagnostic(self))
    }

    pub(crate) fn classify_text_floor(
        &self, wall: Civil, carry_ns: i64,
    ) -> std::result::Result<i128, LocalWallFailure> {
        let wide = wall.epoch_nanoseconds() + carry_ns as i128;
        match self {
            Tz::Named(rules) => Self::resolve_local_wide(wide, rules.local(wall.epoch_seconds()), false),
            _ => Ok(wide - self.fixed_offset_secs().unwrap() as i128 * 1_000_000_000),
        }
    }

    fn resolve_local(&self, wall_ns: i128, local: rules::Local, earliest: bool) -> Result<i64> {
        Self::resolve_local_wide(wall_ns, local, earliest)
            .map_err(|failure| failure.diagnostic(self))
            .and_then(datetime::instant_wide)
    }

    fn resolve_local_wide(
        wall_ns: i128, local: rules::Local, earliest: bool,
    ) -> std::result::Result<i128, LocalWallFailure> {
        let off = match local {
            rules::Local::Unique(off) => off,
            rules::Local::Fold { first, .. } if earliest => first,
            rules::Local::Gap(at) if earliest => return Ok(at as i128 * 1_000_000_000),
            rules::Local::Fold { .. } => return Err(LocalWallFailure::Ambiguous(wall_ns)),
            rules::Local::Gap(_) => return Err(LocalWallFailure::Missing(wall_ns)),
        };
        Ok(wall_ns - off as i128 * 1_000_000_000)
    }

    #[doc(hidden)]
    pub fn localize_from(&self, ns: i64, from: &Tz) -> Result<i64> { self.localize(from.wall(ns)) }

    /// Localize an array using interval cursors, keeping fractions and NaT,
    /// funding the output vector from `sink`.
    #[doc(hidden)]
    pub fn localize_values_in(
        &self,
        values: &[i64],
        from: &Tz,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<crate::AdmittedVec<i64>> {
        let (mut source, mut target) = (from.cursor(), self.cursor());
        let mut val_sink = sink.with_role("localized datetime values");
        let mut out = val_sink.vec::<i64>(values.len())?;
        for &ns in values {
            let localized = if ns == datetime::NAT {
                ns
            } else {
                let wall = ns as i128 + source.offset_secs_at(ns) as i128 * 1_000_000_000;
                target.localize_wall_ns(wall)?
            };
            out.try_push(localized, &mut val_sink)?;
        }
        drop(val_sink);
        Ok(out)
    }

    /// Localize an array using interval cursors, keeping fractions and NaT,
    /// funding the output vector on `res`.
    #[doc(hidden)]
    pub fn localize_values_funded(
        &self,
        values: &[i64],
        from: &Tz,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<Vec<i64>> {
        let (mut source, mut target) = (from.cursor(), self.cursor());
        let mut out = crate::budget::try_alloc_exact_vec::<i64>(
            values.len(),
            res,
            "localized datetime values",
        )?;
        for &ns in values {
            let localized = if ns == datetime::NAT {
                ns
            } else {
                let wall = ns as i128 + source.offset_secs_at(ns) as i128 * 1_000_000_000;
                target.localize_wall_ns(wall)?
            };
            out.push(localized);
        }
        Ok(out)
    }

    /// Replace civil fields, keeping the side of a fold when the destination
    /// repeats. A gap still has no instant.
    #[doc(hidden)]
    pub fn replace_civil(&self, ns: i64, fields: [Option<i64>; 6]) -> Result<i64> {
        let wall = self.wall(ns);
        let keep = [wall.year(), wall.month(), wall.day(), wall.hour(), wall.minute(), wall.second()];
        let target = std::array::from_fn(|i| fields[i].unwrap_or(keep[i]));
        if target == keep && ns != datetime::NAT {
            return Ok(ns);
        }
        let target = civil_fields(target, wall.nanosecond())?;
        if let Tz::Named(rules) = self {
            let local = rules.local(target.epoch_seconds());
            let wide = target.epoch_nanoseconds();
            if let rules::Local::Fold { first, last } = local {
                let later = matches!(
                    rules.local(wall.epoch_seconds()),
                    rules::Local::Fold { first, .. } if self.offset_secs_at(ns) != first
                );
                let off = if later { last } else { first };
                return datetime::instant_wide(wide - i128::from(off) * 1_000_000_000);
            }
            return self.resolve_local(wide, local, false);
        }
        self.localize(target)
    }

    #[doc(hidden)]
    pub fn localize_fields(&self, fields: [i64; 6], nanosecond: u32) -> Result<i64> {
        self.localize(civil_fields(fields, nanosecond)?)
    }

    #[doc(hidden)]
    pub fn zone_name_at(&self, ns: i64) -> String {
        let mut out = String::new();
        self.write_zone_name(ns, &mut out);
        out
    }

    /// Write the zone name into an existing text buffer, borrowing named-zone
    /// abbreviations and writing fixed offsets without an intermediate String.
    pub(crate) fn write_zone_name(&self, ns: i64, out: &mut impl fmt::Write) {
        match self {
            Tz::Naive => {},
            Tz::Utc => { let _ = out.write_str("UTC"); },
            Tz::Offset(s) => { let _ = out.write_str("UTC"); write_offset(*s, ":", out); },
            Tz::Named(rules) => { let _ = out.write_str(&rules.reading(ns.div_euclid(1_000_000_000)).abbr); },
        }
    }

    /// Exact UTF-8 byte length written by [`write_zone_name`](Self::write_zone_name) at `ns`.
    pub(crate) fn zone_name_len_at(&self, ns: i64) -> usize {
        match self {
            Tz::Naive => 0,
            Tz::Utc => 3,
            Tz::Offset(s) => 9 + if s.unsigned_abs().is_multiple_of(60) { 0 } else { 3 },
            Tz::Named(rules) => rules.reading(ns.div_euclid(1_000_000_000)).abbr.len(),
        }
    }

    #[doc(hidden)]
    pub fn wall_to_utc_ns(&self, y: i32, mo: u32, d: u32, h: u32, mi: u32, s: u32) -> Option<i64> {
        self.localize(Civil::new(y as i64, mo as i64, d as i64, h as i64, mi as i64, s as i64, 0)?).ok()
    }

    /// The period a partial date text names in this zone, pandas's partial-string
    /// periods: a year (`2024`), a month (`2024-01`), a day (`2024-01-02`), an hour
    /// (`2024-01-02 10`), a minute (`2024-01-02 10:30`) or a second
    /// (`2024-01-02 10:30:15`), with `T` or a space between the date and the time — as
    /// `[start, end)` instants. A day or longer starts like a calendar period ([`Tz::day_start`]); an
    /// hour, a minute or a second names a wall clock, which must be one real instant —
    /// a DST gap or fold is a `Value` error. `Ok(None)` covers other text and text
    /// finer than `granularity`. A period endpoint outside the
    /// datetime64[ns] range returns an `Overflow` error.
    #[doc(hidden)]
    pub fn period_of_text(
        &self,
        text: &str,
        granularity: crate::PeriodGranularity,
    ) -> Result<Option<(i64, i64)>> {
        let Some((start, end, given)) = civil_period_of_text(text, granularity.max_fields()) else {
            return Ok(None);
        };
        let first = match given {
            1..=3 => self.localize_earliest(start)?,
            _ => self.localize(start)?,
        };
        Ok(Some((first, self.localize_earliest(end)?)))
    }

    /// The first real instant of the local civil day `year-month-day` in this
    /// zone — its midnight, resolved as [`Tz::localize_earliest`] (a midnight a
    /// DST gap skips starts the day where the gap ends). An invalid date is a
    /// `Value` error; a start outside the datetime64[ns] range an `Overflow` error.
    #[doc(hidden)]
    pub fn day_start(&self, year: i64, month: i64, day: i64) -> Result<i64> {
        let midnight = i32::try_from(year).ok().and_then(|_| Civil::new(year, month, day, 0, 0, 0, 0))
            .ok_or_else(|| VolasError::Value(format!("{year:04}-{month:02}-{day:02} is not a valid date")))?;
        self.localize_earliest(midnight)
    }

    fn localize_earliest(&self, wall: Civil) -> Result<i64> {
        match self {
            Tz::Named(rules) => self.resolve_local(wall.epoch_nanoseconds(), rules.local(wall.epoch_seconds()), true),
            _ => self.localize(wall),
        }
    }

    /// The latest real local-grid boundary at or before an instant. Repeated
    /// grid points produce distinct periods; skipped ones resolve to the gap end.
    #[doc(hidden)]
    pub fn floor_local_grid(&self, ns: i64, step_ns: i64) -> Result<i64> {
        self.cursor().floor_local_grid(ns, step_ns)
    }

    /// Canonical name or formatted UTC offset string for this timezone.
    pub fn name(&self) -> String {
        match self {
            Tz::Naive => "naive".to_string(),
            Tz::Utc => "UTC".to_string(),
            Tz::Offset(s) => format_offset(*s, ":"),
            Tz::Named(rules) => rules.key().to_string(),
        }
    }

    /// Whether this timezone is represented by the `Tz::Naive` or `Tz::Utc` variant.
    pub fn is_utc(&self) -> bool { matches!(self, Tz::Naive | Tz::Utc) }
    /// Whether this timezone is timezone-aware (every variant except `Tz::Naive`).
    pub fn is_aware(&self) -> bool { !matches!(self, Tz::Naive) }

    #[doc(hidden)]
    #[inline]
    pub fn offset_secs_at(&self, ns: i64) -> i32 {
        match self {
            Tz::Naive | Tz::Utc => 0,
            Tz::Offset(s) => *s,
            Tz::Named(rules) => rules.reading(ns.div_euclid(1_000_000_000)).offset,
        }
    }

    /// DST seconds derived at load with CPython's zoneinfo algorithm. TZif
    /// stores only total offsets and a DST flag, not a numeric SAVE field.
    #[doc(hidden)]
    pub fn dst_secs_at(&self, ns: i64) -> i32 {
        match self {
            Tz::Named(rules) => rules.reading(ns.div_euclid(1_000_000_000)).dst,
            _ => 0,
        }
    }
}
/// The one UTC-offset grammar (zone specs and the suffix of an offset-aware
/// string): a required sign, then `H`, `HH`, `HHMM`, `HHMMSS`, `HH:MM` or
/// `HH:MM:SS` in ASCII digits, hours < 24, minutes / seconds < 60. Seconds east of
/// UTC, or `None` for anything else (no inner signs, no other digits).
pub(crate) fn parse_offset_seconds(s: &str) -> Option<i32> {
    let (sign, rest) = match s.as_bytes().first()? {
        b'+' => (1, &s[1..]),
        b'-' => (-1, &s[1..]),
        _ => return None,
    };
    let digits = |f: &str, n: usize| -> Option<i32> {
        (f.len() == n && f.bytes().all(|b| b.is_ascii_digit())).then(|| f.parse().ok())?
    };
    let mut fields = [""; 3];
    let mut count = 0usize;
    if rest.contains(':') {
        for part in rest.split(':') {
            if count == 3 {
                return None;
            }
            fields[count] = part;
            count += 1;
        }
    } else if rest.len() == 1 {
        fields[0] = rest;
        count = 1;
    } else if rest.is_ascii() && matches!(rest.len(), 2 | 4 | 6) {
        count = rest.len() / 2;
        for (i, slot) in fields[..count].iter_mut().enumerate() {
            *slot = &rest[i * 2..i * 2 + 2];
        }
    } else {
        return None;
    }
    let mut parts = [0i32; 3];
    for (i, &f) in fields[..count].iter().enumerate() {
        // the hour may be one digit (`+8`, `+8:30`); every other field is two
        let v = if i == 0 && f.len() == 1 { digits(f, 1) } else { digits(f, 2) };
        parts[i] = v?;
    }
    let [h, m, sec] = parts;
    (h < 24 && m < 60 && sec < 60).then_some(sign * (h * 3600 + m * 60 + sec))
}

fn civil_fields(fields: [i64; 6], nanosecond: u32) -> Result<Civil> {
    let [y, m, d, h, mi, s] = fields;
    // Keep the public field domain independent of the wider internal calendar.
    if i32::try_from(y).is_err() {
        return Err(VolasError::Value(format!("civil field {y} is out of range")));
    }
    Civil::new(y, m, d, h, mi, s, nanosecond)
        .ok_or_else(|| VolasError::Value(format!("{fields:?} is not a valid wall clock")))
}

fn civil_period_of_text(text: &str, max_fields: usize) -> Option<(Civil, Civil, usize)> {
    let text = text.trim();
    let (date, time) = match text.split_once(['T', ' ']) {
        Some((d, t)) => (d, Some(t)),
        None => (text, None),
    };
    let digits = |t: &str, n: usize| -> Option<u32> {
        (t.len() == n && t.bytes().all(|b| b.is_ascii_digit())).then(|| t.parse().ok()).flatten()
    };
    let mut fields: Vec<u32> = Vec::with_capacity(6);
    for (i, part) in date.split('-').enumerate() {
        // a date is at most year-month-day
        if i == 3 {
            return None;
        }
        fields.push(digits(part, if i == 0 { 4 } else { 2 })?);
    }
    if let Some(time) = time {
        if fields.len() != 3 {
            return None;
        }
        for part in time.split(':') {
            fields.push(digits(part, 2)?);
        }
    }
    let given = fields.len();
    if given > max_fields.min(6) {
        return None;
    }
    let at = |i: usize, default: u32| fields.get(i).copied().unwrap_or(default);
    let start = Civil::new(at(0, 0) as i64, at(1, 1) as i64, at(2, 1) as i64,
        at(3, 0) as i64, at(4, 0) as i64, at(5, 0) as i64, 0)?;
    let end = match given {
        1 => Civil::new(start.year() + 1, 1, 1, 0, 0, 0, 0)?,
        2 => Civil::new(start.year() + i64::from(start.month() == 12), start.month() % 12 + 1, 1, 0, 0, 0, 0)?,
        3 => start.checked_add_seconds(86_400)?,
        4 => start.checked_add_seconds(3_600)?,
        5 => start.checked_add_seconds(60)?,
        _ => start.checked_add_seconds(1)?,
    };
    Some((start, end, given))
}

/// Render `secs` east of UTC as `±HH<sep>MM`, plus `<sep>SS` when the offset is not
/// a whole minute (a historical LMT offset such as Kolkata's `+05:21:10`) — never
/// truncated, so the text parses back to the same offset.
pub fn format_offset(secs: i32, sep: &str) -> String {
    let mut out = String::new();
    write_offset(secs, sep, &mut out);
    out
}

pub(crate) fn write_offset(secs: i32, sep: &str, out: &mut impl fmt::Write) {
    let sign = if secs < 0 { '-' } else { '+' };
    let a = secs.unsigned_abs();
    write!(out, "{sign}{:02}{sep}{:02}", a / 3600, a % 3600 / 60).unwrap();
    if !a.is_multiple_of(60) {
        write!(out, "{sep}{:02}", a % 60).unwrap();
    }
}
