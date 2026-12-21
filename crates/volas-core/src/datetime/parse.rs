//! Civil text parsing. Parsing constructs one validated wall clock; applying a
//! numeric or named zone and checking the instant range stay with their owners.

use super::{
    civil::{self, CivilError},
    format::{self, Spec, Token, MONTHS, WEEKDAYS},
    Civil, ParseFailure,
};
use crate::{
    error::{Result, VolasError},
    tz::{parse_offset_seconds, Tz},
};
use std::num::IntErrorKind;

/// Text may use leap-second notation. Keep its extra second outside the civil
/// clock so the zone classifies the preceding wall second, then check only the
/// resulting instant's range after the carry has been applied.
pub(super) struct ParsedWall {
    pub civil: Civil,
    pub carry: i64,
    pub sub_ns: bool,
}

impl ParsedWall {
    fn new(civil: Civil, leap: bool, sub_ns: bool) -> Self {
        Self {
            civil,
            carry: i64::from(leap) * 1_000_000_000,
            sub_ns,
        }
    }

    pub fn offset_floor(&self, offset: i32) -> i128 {
        self.civil.epoch_nanoseconds() + i128::from(self.carry)
            - i128::from(offset) * i128::from(super::NS_PER_SEC)
    }
}

/// A parsed signed integer token, keeping valid-syntax `i64` overflow distinct
/// from malformed text so callers finish format/calendar validation before
/// classifying the failure as [`VolasError::Overflow`] vs [`VolasError::Value`].
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum ParsedInt {
    Value(i64),
    Overflow { leap: bool },
}

fn parse_signed_int(text: &str) -> Option<ParsedInt> {
    if !super::signed_ascii_integer(text) {
        return None;
    }
    match text.parse::<i64>() {
        Ok(n) => Some(ParsedInt::Value(n)),
        Err(err) if matches!(err.kind(), IntErrorKind::PosOverflow | IntErrorKind::NegOverflow) => {
            let tail = &text[text.len().saturating_sub(4)..];
            let mod400 = tail.parse::<i64>().unwrap_or(0) % 400;
            let leap = civil::is_leap_year(if text.starts_with('-') { -mod400 } else { mod400 });
            Some(ParsedInt::Overflow { leap })
        }
        Err(_) => None,
    }
}

/// Supported numeric date and time forms without a zone suffix.
pub(super) fn naive_wall(text: &str) -> std::result::Result<ParsedWall, ParseFailure> {
    let (date, time) = text
        .split_once(['T', ' '])
        .map_or((text, None), |(d, t)| (d, Some(t)));
    let sep = if date.contains('/') { '/' } else { '-' };
    let mut parts = date.rsplitn(3, sep);
    let day = decimal(parts.next().ok_or(ParseFailure::Invalid)?).ok_or(ParseFailure::Invalid)?;
    let month = decimal(parts.next().ok_or(ParseFailure::Invalid)?).ok_or(ParseFailure::Invalid)?;
    let year = parse_signed_int(parts.next().ok_or(ParseFailure::Invalid)?)
        .ok_or(ParseFailure::Invalid)?;
    let (hour, minute, second, nano, sub_ns) = match time {
        Some(t) => time_parts(t.trim_start(), true)?,
        None => (0, 0, 0, 0, false),
    };
    match year {
        ParsedInt::Value(y) => match Civil::try_new(y, month, day, hour, minute, second.min(59), nano) {
            Ok(civil) => Ok(ParsedWall::new(civil, second == 60, sub_ns)),
            Err(CivilError::Overflow) => Err(ParseFailure::Overflow { sub_ns }),
            Err(CivilError::Invalid) => Err(ParseFailure::Invalid),
        },
        ParsedInt::Overflow { leap } => {
            let ref_year = if leap { 2000 } else { 2001 };
            let max_day = civil::days_in_month(ref_year, month).ok_or(ParseFailure::Invalid)?;
            if !(1..=max_day).contains(&day) {
                return Err(ParseFailure::Invalid);
            }
            Err(ParseFailure::Overflow { sub_ns })
        }
    }
}

pub(super) fn time_parts(text: &str, fractions: bool) -> std::result::Result<(i64, i64, i64, u32, bool), ParseFailure> {
    let mut parts = text.split(':');
    let h = decimal(parts.next().ok_or(ParseFailure::Invalid)?).ok_or(ParseFailure::Invalid)?;
    let m = decimal(parts.next().ok_or(ParseFailure::Invalid)?).ok_or(ParseFailure::Invalid)?;
    let (s, nano, sub_ns) = match parts.next() {
        Some(sec) => match sec.split_once('.') {
            Some((sec, frac)) if fractions => {
                let s = decimal(sec).ok_or(ParseFailure::Invalid)?;
                let (nano, sub_ns) = fraction_locate(frac)?;
                (s, nano, sub_ns)
            }
            _ => (decimal(sec).ok_or(ParseFailure::Invalid)?, 0, false),
        },
        None => (0, 0, false),
    };
    if parts.next().is_some() || h > 23 || m > 59 || s > 60 {
        return Err(ParseFailure::Invalid);
    }
    Ok((h, m, s, nano, sub_ns))
}

fn decimal(text: &str) -> Option<i64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn fraction_locate(text: &str) -> std::result::Result<(u32, bool), ParseFailure> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ParseFailure::Invalid);
    }
    let sub_ns = text.len() > 9 && text.as_bytes()[9..].iter().any(|&b| b != b'0');
    let n = text
        .bytes()
        .take(9)
        .fold(0u32, |n, b| n * 10 + u32::from(b - b'0'));
    Ok((n * 10u32.pow(9 - text.len().min(9) as u32), sub_ns))
}

#[derive(Clone, Default, Hash, PartialEq, Eq)]
struct Fields {
    year: Option<ParsedInt>,
    century: Option<i64>,
    year2: Option<i64>,
    month: Option<i64>,
    day: Option<i64>,
    ordinal: Option<i64>,
    quarter: Option<i64>,
    iso_year: Option<ParsedInt>,
    iso_year2: Option<i64>,
    iso_week: Option<i64>,
    week_sun: Option<i64>,
    week_mon: Option<i64>,
    weekday: Option<i64>,
    hour: Option<i64>,
    hour12: Option<i64>,
    pm: Option<i64>,
    minute: Option<i64>,
    second: Option<i64>,
    nano: Option<i64>,
    sub_ns: bool,
    timestamp: Option<ParsedInt>,
    offset: Option<i64>,
}

fn expand_year(year: i64, century: Option<i64>) -> i64 {
    century.unwrap_or(if year < 69 { 20 } else { 19 }) * 100 + year
}

fn put<T: Copy + PartialEq>(field: &mut Option<T>, value: T) -> Option<()> {
    if field.is_some_and(|old| old != value) {
        return None;
    }
    *field = Some(value);
    Some(())
}

impl Fields {
    fn numeric(&mut self, code: char, parsed: ParsedInt) -> Option<()> {
        match code {
            'Y' => return put(&mut self.year, parsed),
            'G' => return put(&mut self.iso_year, parsed),
            's' => return put(&mut self.timestamp, parsed),
            _ => {}
        }
        let ParsedInt::Value(n) = parsed else {
            return None;
        };
        let (field, lo, hi) = match code {
            'C' => (&mut self.century, 0, 99),
            'y' => (&mut self.year2, 0, 99),
            'g' => (&mut self.iso_year2, 0, 99),
            'm' => (&mut self.month, 1, 12),
            'd' | 'e' => (&mut self.day, 1, 31),
            'j' => (&mut self.ordinal, 1, 366),
            'q' => (&mut self.quarter, 1, 4),
            'V' => (&mut self.iso_week, 1, 53),
            'U' => (&mut self.week_sun, 0, 53),
            'W' => (&mut self.week_mon, 0, 53),
            'u' => {
                return if (1..=7).contains(&n) {
                    put(&mut self.weekday, n - 1)
                } else {
                    None
                }
            }
            'w' => {
                return if (0..7).contains(&n) {
                    put(&mut self.weekday, (n + 6) % 7)
                } else {
                    None
                }
            }
            'H' | 'k' => (&mut self.hour, 0, 23),
            'I' | 'l' => (&mut self.hour12, 1, 12),
            'M' => (&mut self.minute, 0, 59),
            'S' => (&mut self.second, 0, 60),
            'f' => (&mut self.nano, 0, 999_999_999),
            _ => unreachable!("only numeric format fields reach this owner"), // LCOV_EXCL_LINE
        };
        if !(lo..=hi).contains(&n) {
            return None;
        }
        put(field, n)
    }

    fn year(&self) -> Option<ParsedInt> {
        self.year.or_else(|| self.year2.map(|y| ParsedInt::Value(expand_year(y, self.century))))
    }

    fn resolved_hour(&self) -> Option<i64> {
        let hour = if let Some(hour) = self.hour {
            hour
        } else if self.hour12.is_some() || self.pm.is_some() {
            self.hour12? % 12 + self.pm.unwrap_or(0) * 12
        } else {
            0
        };
        if self.hour12.is_some_and(|h12| h12 != (hour + 11) % 12 + 1)
            || self.pm.is_some_and(|pm| pm != hour / 12)
        {
            return None;
        }
        Some(hour)
    }

    fn wall(&self) -> Option<std::result::Result<ParsedWall, ExplicitFailure>> {
        let nano = self.nano.unwrap_or(0) as u32;
        let overflow = || {
            if self.sub_ns { ExplicitFailure::Precision } else { ExplicitFailure::Range }
        };
        let from_days = |days: i64| -> std::result::Result<Civil, CivilError> {
            let (y, m, d) = civil::civil_from_days(days);
            Civil::try_new(y, m, d, 0, 0, 0, 0)
        };
        let date = if let Some(ts) = self.timestamp {
            let ParsedInt::Value(ts) = ts else {
                return Some(Err(overflow()));
            };
            let Some(shifted) = ts.checked_add(self.offset.unwrap_or(0)) else {
                return Some(Err(overflow()));
            };
            Civil::from_epoch_seconds(shifted, nano)
        } else {
            let hour = self.resolved_hour()?;
            let year = self.year();
            let iso_year = self.iso_year
                .or_else(|| self.iso_year2.map(|y| ParsedInt::Value(expand_year(y, None))));
            let iso_date = iso_year.zip(self.iso_week.zip(self.weekday));
            // A complete ISO date supplies the calendar year for any
            // redundant month, day or ordinal when no calendar year was read.
            let calendar_year = year.is_some() || iso_date.is_none();
            let date_res: std::result::Result<Civil, CivilError> =
                if let Some(ParsedInt::Overflow { leap }) = year.filter(|_| calendar_year) {
                    let ref_year = if leap { 2000 } else { 2001 };
                    if let Some(m) = self.month {
                        let max_day = civil::days_in_month(ref_year, m)?;
                        if self.day.is_some_and(|d| !(1..=max_day).contains(&d)) {
                            return None;
                        }
                        if self.quarter.is_some_and(|q| q != (m - 1) / 3 + 1) {
                            return None;
                        }
                    }
                    if self.ordinal.is_some_and(|o| o > if leap { 366 } else { 365 }) {
                        return None;
                    }
                    Err(CivilError::Overflow)
                } else if let Some((ParsedInt::Overflow { .. }, _)) = iso_date.filter(|_| !calendar_year) {
                    Err(CivilError::Overflow)
                } else {
                    let y = match year {
                        Some(ParsedInt::Value(y)) => y,
                        Some(ParsedInt::Overflow { .. }) => unreachable!("handled above"),
                        None => 1900,
                    };
                    if let Some((m, d)) = self.month.zip(self.day).filter(|_| calendar_year) {
                        Civil::try_new(y, m, d, 0, 0, 0, 0)
                    } else if let Some(ordinal) = self.ordinal.filter(|_| calendar_year) {
                        if ordinal > if civil::is_leap_year(y) { 366 } else { 365 } {
                            return None;
                        }
                        match civil::checked_days_from_civil(y, 1, 1)
                            .and_then(|d| d.checked_add(ordinal - 1))
                        {
                            Some(days) => from_days(days),
                            None => Err(CivilError::Overflow),
                        }
                    } else if let Some((ParsedInt::Value(iy), (week, weekday))) = iso_date {
                        // checked: a year at the edge of the calendar is no instant, never a wrap
                        match civil::checked_days_from_civil(iy, 1, 4)
                            .and_then(|jan4| jan4.checked_sub(jan4.checked_add(3)?.rem_euclid(7)))
                            .and_then(|monday| monday.checked_add((week - 1).checked_mul(7)?)?.checked_add(weekday))
                        {
                            Some(days) => from_days(days),
                            None => Err(CivilError::Overflow),
                        }
                    } else if let Some((weekday, week)) = self.weekday.zip(self.week_sun.or(self.week_mon)) {
                        match civil::checked_days_from_civil(y, 1, 1).and_then(|jan1| {
                            let (jan_weekday, weekday) = if self.week_sun.is_some() {
                                (jan1.checked_add(4)?.rem_euclid(7), (weekday + 1) % 7)
                            } else {
                                (jan1.checked_add(3)?.rem_euclid(7), weekday)
                            };
                            let first = jan1.checked_add((7 - jan_weekday) % 7)?;
                            first.checked_add((week - 1).checked_mul(7)?)?.checked_add(weekday)
                        }) {
                            Some(days) => from_days(days),
                            None => Err(CivilError::Overflow),
                        }
                    } else if self.iso_year.is_some() || self.iso_year2.is_some() || self.iso_week.is_some()
                        || self.week_sun.is_some() || self.week_mon.is_some()
                    {
                        return None;
                    } else {
                        Civil::try_new(y, self.month.unwrap_or(1), self.day.unwrap_or(1), 0, 0, 0, 0)
                    }
                };
            let date = match date_res {
                Ok(c) => c,
                Err(CivilError::Invalid) => return None,
                Err(CivilError::Overflow) => return Some(Err(overflow())),
            };
            match date.with_time(
                hour,
                self.minute.unwrap_or(0),
                self.second.unwrap_or(0).min(59),
                nano,
            ) {
                Some(c) => c,
                None => return Some(Err(overflow())),
            }
        };
        self.matches(date)
            .then_some(Ok(ParsedWall::new(date, self.second == Some(60), false)))
    }

    fn matches(&self, c: Civil) -> bool {
        let equal = |field: Option<i64>, value| field.is_none_or(|n| n == value);
        let equal_parsed = |field: Option<ParsedInt>, value| {
            field.is_none_or(|p| p == ParsedInt::Value(value))
        };
        let (iy, iw, _) = c.iso_calendar();
        equal_parsed(self.year, c.year())
            && equal(self.century, c.year().div_euclid(100))
            && equal(self.year2, c.year().rem_euclid(100))
            && equal(self.month, c.month())
            && equal(self.day, c.day())
            && equal(self.ordinal, c.day_of_year())
            && equal(self.quarter, c.quarter())
            && equal_parsed(self.iso_year, iy)
            && equal(self.iso_year2, iy.rem_euclid(100))
            && equal(self.iso_week, iw)
            && equal(
                self.week_sun,
                (c.day_of_year() + 6 - (c.weekday() + 1) % 7) / 7,
            )
            && equal(self.week_mon, (c.day_of_year() + 6 - c.weekday()) / 7)
            && equal(self.weekday, c.weekday())
            && equal(self.hour, c.hour())
            && equal(self.hour12, (c.hour() + 11) % 12 + 1)
            && equal(self.pm, c.hour() / 12)
            && equal(self.minute, c.minute())
            && equal(self.second.map(|s| s.min(59)), c.second())
    }
}

fn read_number(text: &mut &str, width: usize, signed: bool) -> Option<ParsedInt> {
    *text = text.trim_start();
    let sign = usize::from(signed && text.starts_with(['+', '-']));
    let count = text[sign..]
        .bytes()
        .take(width)
        .take_while(u8::is_ascii_digit)
        .count();
    if count == 0 {
        return None;
    }
    let n = parse_signed_int(&text[..sign + count])?;
    *text = &text[sign + count..];
    Some(n)
}

fn read_name(text: &mut &str, names: &[&str], full: bool) -> Option<i64> {
    let (n, matched) = names.iter().enumerate().find_map(|(n, name)| {
        let name = if full { *name } else { &name[..3] };
        text.get(..name.len())
            .filter(|v| v.eq_ignore_ascii_case(name))
            .map(|_| (n, name.len()))
    })?;
    *text = &text[matched..];
    Some(n as i64)
}

/// Every legal numeric offset fits within `+HH:MM:SS`. Try the longest valid
/// prefix first while letting the remaining format decide where it ends.
fn offsets(text: &str, short: bool, terminal: bool) -> impl Iterator<Item = (&str, i64)> {
    let utc = text.strip_prefix(['Z', 'z']).filter(|rest| !terminal || rest.is_empty())
        .map(|rest| (rest, 0));
    let end = text.bytes().take(9).enumerate().take_while(|&(i, byte)| {
        if i == 0 { matches!(byte, b'+' | b'-') } else { byte.is_ascii_digit() || byte == b':' }
    }).count();
    let first = if terminal { text.len().max(2) } else { 2 };
    utc.into_iter().chain((first..=end).rev().filter_map(move |end| {
        let prefix = text.get(..end)?;
        if !short && prefix.bytes().filter(u8::is_ascii_digit).count() < 4 {
            return None;
        }
        Some((&text[end..], i64::from(parse_offset_seconds(prefix)?)))
    }))
}

/// The established `%+` form: RFC3339 with optional component padding,
/// case-insensitive T/Z/UTC, and whitespace around separators.
fn read_rfc3339_wall(text: &mut &str, p: &mut Fields) -> std::result::Result<(), ParseFailure> {
    for (code, separator) in [('Y', None), ('m', Some('-')), ('d', Some('-'))] {
        if let Some(separator) = separator {
            *text = text.trim_start().strip_prefix(separator).ok_or(ParseFailure::Invalid)?;
        }
        let width = if code == 'Y' {
            if text.trim_start().starts_with(['+', '-']) {
                usize::MAX
            } else {
                4
            }
        } else {
            2
        };
        let n = read_number(text, width, code == 'Y').ok_or(ParseFailure::Invalid)?;
        p.numeric(code, n).ok_or(ParseFailure::Invalid)?;
    }
    *text = text.strip_prefix(['T', 't', ' ']).ok_or(ParseFailure::Invalid)?;
    for (code, separator) in [('H', None), ('M', Some(':')), ('S', Some(':'))] {
        if let Some(separator) = separator {
            *text = text.trim_start().strip_prefix(separator).ok_or(ParseFailure::Invalid)?;
        }
        let n = read_number(text, 2, false).ok_or(ParseFailure::Invalid)?;
        p.numeric(code, n).ok_or(ParseFailure::Invalid)?;
    }
    if let Some(rest) = text.strip_prefix('.') {
        let count = rest.bytes().take_while(u8::is_ascii_digit).count();
        let (nano, sub_ns) = fraction_locate(&rest[..count])?;
        put(&mut p.nano, nano as i64).ok_or(ParseFailure::Invalid)?;
        p.sub_ns |= sub_ns;
        *text = &rest[count..];
    }
    *text = text.trim_start();
    Ok(())
}

fn read_field(text: &mut &str, p: &mut Fields, spec: Spec) -> std::result::Result<(), ParseFailure> {
    let code = spec.code;
    match code {
        'a' | 'A' => put(&mut p.weekday, read_name(text, &WEEKDAYS, code == 'A').ok_or(ParseFailure::Invalid)?).ok_or(ParseFailure::Invalid),
        'b' | 'B' | 'h' => put(&mut p.month, read_name(text, &MONTHS, code == 'B').ok_or(ParseFailure::Invalid)? + 1).ok_or(ParseFailure::Invalid),
        'p' | 'P' => put(&mut p.pm, read_name(text, &["AM", "PM"], true).ok_or(ParseFailure::Invalid)?).ok_or(ParseFailure::Invalid),
        // A fraction of a second is left-aligned (`.5` is half a second): `%.f`, a
        // fixed-width `%3f` / `%6f` / `%9f`, and plain `%f`. Nonzero digits past
        // nanoseconds raise PrecisionLoss; trailing zeros are accepted.
        'f' if spec.dot || spec.digits != 0 || spec.pad.is_none() => {
            if spec.dot {
                if !text.starts_with('.') {
                    return Ok(());
                }
                *text = &text[1..];
            }
            let max = match spec.digits {
                0 => usize::MAX,
                digits => digits,
            };
            let count = text
                .bytes()
                .take(max)
                .take_while(u8::is_ascii_digit)
                .count();
            if count == 0 || (spec.digits > 0 && count != max) {
                return Err(ParseFailure::Invalid);
            }
            let (nano, sub_ns) = fraction_locate(&text[..count])?;
            *text = &text[count..];
            put(&mut p.nano, nano as i64).ok_or(ParseFailure::Invalid)?;
            p.sub_ns |= sub_ns;
            Ok(())
        }
        _ => {
            let width = match code {
                'Y' | 'G' if !text.trim_start().starts_with(['+', '-']) => 4,
                'Y' | 'G' | 's' => usize::MAX,
                'j' => 3,
                'f' => 9,
                'q' | 'u' | 'w' => 1,
                _ => 2,
            };
            let n = read_number(text, width, matches!(code, 'Y' | 'G' | 's')).ok_or(ParseFailure::Invalid)?;
            p.numeric(code, n).ok_or(ParseFailure::Invalid)
        }
    }
}

/// A numeric offset can have several valid prefixes. Resume at the next token
/// with the next candidate after a mismatch, using a stack independent of the
/// call stack for arbitrarily long formats.
/// Policy for handling unparseable text cells when parsing datetimes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatetimeParseErrors {
    Raise,
    Coerce,
}

enum ExplicitFailure {
    Mismatch,
    Precision,
    Range,
    Localize(crate::tz::LocalWallFailure),
}

type ParseDiagnosticParts<'a> = ([&'a str; 7], fn(String) -> VolasError);

impl ExplicitFailure {
    fn diagnostic_parts<'a>(
        self,
        input: &'a str,
        format: &'a str,
        tz: &Tz,
        errors: DatetimeParseErrors,
    ) -> Result<Option<ParseDiagnosticParts<'a>>> {
        use ExplicitFailure::*;
        if errors == DatetimeParseErrors::Coerce && !matches!(self, Range) {
            return Ok(None);
        }
        let (input, input_suffix) = super::text_preview(input);
        let (format, format_suffix) = super::text_preview(format);
        match self {
            Mismatch => Ok(Some((
                ["\"", input, input_suffix, "\" does not match format \"", format, format_suffix, "\""],
                VolasError::Value,
            ))),
            Range => Ok(Some((
                ["\"", input, input_suffix, "\" is outside the datetime64[ns] range", "", "", ""],
                VolasError::Overflow,
            ))),
            Precision => Err(super::sub_nanosecond_precision_loss()),
            Localize(failure) => Err(failure.diagnostic(tz)),
        }
    }

    fn finish(
        self,
        input: &str,
        format: &str,
        tz: &Tz,
        errors: DatetimeParseErrors,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Option<i64>> {
        let Some((parts, wrap)) = self.diagnostic_parts(input, format, tz, errors)? else {
            return Ok(None);
        };
        let len = parts.iter().map(|part| part.len()).sum();
        let mut diag_sink = sink.with_role("strptime diagnostic");
        let mut message = diag_sink.string(len)?;
        for part in parts {
            message.try_push_str(part, &mut diag_sink)?;
        }
        drop(diag_sink);
        Err(wrap(message.into_parts().0))
    }

    fn finish_funded(
        self,
        input: &str,
        format: &str,
        tz: &Tz,
        errors: DatetimeParseErrors,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<Option<i64>> {
        let Some((parts, wrap)) = self.diagnostic_parts(input, format, tz, errors)? else {
            return Ok(None);
        };
        let len = parts.iter().map(|part| part.len()).sum();
        let mut msg = crate::budget::try_alloc_exact_string(len, res, "strptime diagnostic")?;
        for part in parts {
            msg.push_str(part);
        }
        let cap = msg.capacity() as u64;
        res.shrink(cap);
        Err(wrap(msg))
    }
}

type ParseAlt<'a, 't> = (&'a str, &'t [Token<'t>], Fields);

trait ParseScratch<'a, 't> {
    fn has_state(&self) -> bool;
    fn mark_explored(&mut self, key: (usize, usize, Fields)) -> Result<bool>;
    fn push_alts(&mut self, fields: &Fields, tokens: &'t [Token<'t>], items: impl Iterator<Item = (&'a str, i64)>) -> Result<()>;
    fn pop_alt(&mut self) -> Option<ParseAlt<'a, 't>>;
}

struct SinkScratch<'a, 't, 's, 'b, 'r> {
    alts: crate::materialization::AdmittedVec<ParseAlt<'a, 't>>,
    explored: Option<crate::materialization::AdmittedHashSet<(usize, usize, Fields)>>,
    sink: &'r mut crate::AllocSink<'s, 'b>,
}

impl<'a, 't> ParseScratch<'a, 't> for SinkScratch<'a, 't, '_, '_, '_> {
    fn has_state(&self) -> bool { !self.alts.is_empty() || self.explored.is_some() }
    fn mark_explored(&mut self, key: (usize, usize, Fields)) -> Result<bool> {
        if self.explored.is_none() {
            self.explored = Some(self.sink.hash_set::<(usize, usize, Fields), crate::SeededHashBuilder>(0)?);
        }
        self.explored.as_mut().unwrap().try_insert(key, self.sink)
    }
    fn push_alts(&mut self, fields: &Fields, tokens: &'t [Token<'t>], items: impl Iterator<Item = (&'a str, i64)>) -> Result<()> {
        let start = self.alts.len();
        if self.alts.capacity() == 0 { self.alts.try_reserve_exact(4, self.sink)?; }
        for (rest, offset) in items {
            let mut option = fields.clone();
            option.offset = Some(offset);
            self.alts.try_push((rest, tokens, option), self.sink)?;
        }
        self.alts.as_mut_slice()[start..].reverse();
        Ok(())
    }
    fn pop_alt(&mut self) -> Option<ParseAlt<'a, 't>> {
        if self.alts.is_empty() { return None; }
        let empty = crate::materialization::AdmittedVec::from_parts(Vec::new(), crate::materialization::AllocationOwner::untracked(""));
        let (mut vec, owner) = std::mem::replace(&mut self.alts, empty).into_parts();
        let alt = vec.pop();
        self.alts = crate::materialization::AdmittedVec::from_parts(vec, owner);
        alt
    }
}

struct FundedScratch<'a, 't, 'r> {
    alts: Vec<ParseAlt<'a, 't>>,
    explored: Option<crate::budget::ReservationHashSet<(usize, usize, Fields)>>,
    res: &'r mut crate::budget::MemoryReservation,
}

impl Drop for FundedScratch<'_, '_, '_> {
    fn drop(&mut self) {
        let bytes = (self.alts.capacity() as u128).saturating_mul(std::mem::size_of::<ParseAlt<'_, '_>>() as u128);
        self.alts = Vec::new();
        self.res.shrink(bytes.min(u64::MAX as u128) as u64);
    }
}

impl<'a, 't> ParseScratch<'a, 't> for FundedScratch<'a, 't, '_> {
    fn has_state(&self) -> bool { !self.alts.is_empty() || self.explored.is_some() }
    fn mark_explored(&mut self, key: (usize, usize, Fields)) -> Result<bool> {
        if self.explored.is_none() {
            let budget = self.res.budget().ok_or_else(|| VolasError::allocator_failure(1, "strptime offset candidates"))?;
            self.explored = Some(crate::budget::ReservationHashSet::try_with_capacity(0, &budget, "strptime offset candidates")?);
        }
        self.explored.as_mut().unwrap().try_insert(key)
    }
    fn push_alts(&mut self, fields: &Fields, tokens: &'t [Token<'t>], items: impl Iterator<Item = (&'a str, i64)>) -> Result<()> {
        let start = self.alts.len();
        for (rest, offset) in items {
            let mut option = fields.clone();
            option.offset = Some(offset);
            crate::budget::try_push_exact_vec(&mut self.alts, (rest, tokens, option), self.res, "strptime offset candidates")?;
        }
        self.alts[start..].reverse();
        Ok(())
    }
    fn pop_alt(&mut self) -> Option<ParseAlt<'a, 't>> { self.alts.pop() }
}

fn read_tokens_with<'a, 't>(
    mut text: &'a str,
    mut tokens: &'t [Token<'t>],
    tz: &Tz,
    scratch: &mut impl ParseScratch<'a, 't>,
) -> Result<std::result::Result<i64, ExplicitFailure>> {
    let mut fields = Fields::default();
    let mut deferred_err = None;
    loop {
        let mut alloc_err = None;
        let parsed = (|| -> Option<std::result::Result<i64, ExplicitFailure>> {
            while let Some((token, tail)) = tokens.split_first() {
                tokens = tail;
                match token {
                    Token::Literal(literal) => text = text.strip_prefix(literal)?,
                    Token::Space(_) => text = text.trim_start(),
                    Token::Field(spec) if matches!(spec.code, 'z' | '+') => {
                        if spec.code == '+' {
                            read_rfc3339_wall(&mut text, &mut fields).ok()?;
                            if text.get(..3).is_some_and(|s| s.eq_ignore_ascii_case("UTC")) {
                                text = &text[3..];
                                put(&mut fields.offset, 0)?;
                                continue;
                            }
                        }
                        let short = spec.code == '+' || spec.alternate || spec.colons == 3;
                        let mut candidates = offsets(text, short, tokens.is_empty())
                            .filter(|&(_, off)| fields.offset.is_none_or(|prev| prev == off));
                        let (rest, offset) = candidates.next()?;
                        if let Some(second) = candidates.next() {
                            if scratch.has_state() {
                                match scratch.mark_explored((text.len(), tokens.len(), fields.clone())) {
                                    Ok(false) => return None,
                                    Ok(true) => {}
                                    Err(err) => { alloc_err = Some(err); return None; }
                                }
                            }
                            if let Err(err) = scratch.push_alts(&fields, tokens, std::iter::once(second).chain(candidates)) {
                                alloc_err = Some(err);
                                return None;
                            }
                        }
                        text = rest;
                        fields.offset = Some(offset);
                    }
                    Token::Field(spec) => { read_field(&mut text, &mut fields, *spec).ok()?; }
                }
            }
            if !text.is_empty() { return None; }
            let wall = match fields.wall()? { Ok(wall) => wall, Err(err) => return Some(Err(err)) };
            let floor = match (fields.offset, fields.timestamp) {
                (None, None) => tz.classify_text_floor(wall.civil, wall.carry),
                (offset, _) => Ok(wall.offset_floor(offset.unwrap_or(0) as i32)),
            };
            Some(floor.map_err(ExplicitFailure::Localize).and_then(|floor| {
                if fields.sub_ns { return Err(ExplicitFailure::Precision); }
                i64::try_from(floor).ok().filter(|&ns| ns != super::NAT).ok_or(ExplicitFailure::Range)
            }))
        })();
        if let Some(err) = alloc_err { return Err(err); }
        match parsed {
            Some(Ok(ns)) => return Ok(Ok(ns)),
            Some(Err(err)) => deferred_err = Some(err),
            None => {}
        }
        let Some(alt) = scratch.pop_alt() else {
            return Ok(Err(deferred_err.unwrap_or(ExplicitFailure::Mismatch)));
        };
        (text, tokens, fields) = alt;
    }
}

fn read_tokens<'t>(input: &str, tokens: &'t [Token<'t>], tz: &Tz, sink: &mut crate::AllocSink<'_, '_>) -> Result<std::result::Result<i64, ExplicitFailure>> {
    let mut role_sink = sink.with_role("strptime offset candidates");
    let alts = role_sink.vec(0)?;
    read_tokens_with(input, tokens, tz, &mut SinkScratch { alts, explored: None, sink: &mut role_sink })
}

fn read_tokens_funded<'t>(input: &str, tokens: &'t [Token<'t>], tz: &Tz, res: &mut crate::budget::MemoryReservation) -> Result<std::result::Result<i64, ExplicitFailure>> {
    read_tokens_with(input, tokens, tz, &mut FundedScratch { alts: Vec::new(), explored: None, res })
}

const INLINE_TOKENS: usize = 8;

struct ParseTokens<'a> {
    inline: [Token<'a>; INLINE_TOKENS],
    len: usize,
    heap: Option<crate::materialization::AdmittedVec<Token<'a>>>,
}

fn validate_inline_tokens<'a>(fmt: &'a str) -> Result<([Token<'a>; INLINE_TOKENS], usize)> {
    let mut inline = [Token::Literal(""); INLINE_TOKENS];
    let mut len = 0;
    let mut has_z_name = false;
    if format::tokenize(fmt, &mut |token| {
        if matches!(token, Token::Field(Spec { code: 'Z', .. })) { has_z_name = true; }
        if let Some(slot) = inline.get_mut(len) { *slot = token; }
        len += 1;
    }).is_none() {
        return Err(VolasError::Value(format!("invalid strptime format {fmt:?}")));
    }
    if has_z_name {
        let (format, format_suffix) = super::text_preview(fmt);
        return Err(VolasError::Value(format!(
            "format \"{format}{format_suffix}\": %Z (a time-zone name) is not supported — use a numeric offset (%z / %:z), or parse without format= and localize"
        )));
    }
    Ok((inline, len))
}

impl<'a> ParseTokens<'a> {
    fn compile(fmt: &'a str, sink: &mut crate::AllocSink<'_, '_>) -> Result<Self> {
        let (inline, len) = validate_inline_tokens(fmt)?;
        let heap = if len > INLINE_TOKENS {
            let mut token_sink = sink.with_role("strptime format tokens");
            let tokens = format::tokens_in(fmt, &mut token_sink)?;
            drop(token_sink);
            tokens
        } else {
            None
        };
        Ok(Self { inline, len, heap })
    }

    fn as_slice(&self) -> &[Token<'a>] {
        match &self.heap {
            Some(heap) => heap.as_slice(),
            None => &self.inline[..self.len],
        }
    }
}

/// [`crate::materialization::AllocLayout`] for compiling a [`Strptime`] format
/// inside an [`crate::materialization::AllocPlan`] / [`crate::materialization::FundedPlan`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct StrptimeLayout<'a>(pub(crate) &'a str);

impl<'a> crate::materialization::AllocLayout for StrptimeLayout<'a> {
    type Output = Strptime<'a>;

    fn exact_bytes(&self) -> Result<u128> {
        Strptime::token_layout(self.0)?.exact_bytes()
    }

    fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Self::Output> {
        Strptime::new_in(self.0, sink)
    }
}

/// An explicit format compiled once for a scalar or a batch of text values.
pub struct Strptime<'a> {
    fmt: &'a str,
    tokens: ParseTokens<'a>,
}

impl<'a> Strptime<'a> {
    /// Exact byte layout of the heap token storage required by [`Self::new_in`],
    /// without allocating. Invalid formats and `%Z` are rejected by [`Self::new_in`]
    /// before any heap token allocation, so their layout is zero bytes (deferring
    /// format errors until a parseable cell is actually encountered).
    pub(crate) fn token_layout(fmt: &str) -> Result<crate::materialization::VecLayout<u8>> {
        let mut count = 0usize;
        let mut has_z_name = false;
        let ok = format::tokenize(fmt, &mut |token| {
            count += 1;
            if matches!(token, Token::Field(Spec { code: 'Z', .. })) {
                has_z_name = true;
            }
        });
        if ok.is_none() || has_z_name || count <= INLINE_TOKENS {
            return Ok(crate::materialization::VecLayout::new(0));
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<Token<'static>>())
            .ok_or_else(|| crate::materialization::capacity_overflow("strptime format tokens"))?;
        Ok(crate::materialization::VecLayout::new(bytes))
    }

    /// Compile and validate an explicit format against `sink` at construction time.
    /// Rejects invalid format strings and `%Z` immediately so `Coerce` never swallows format errors.
    pub fn new_in(fmt: &'a str, sink: &mut crate::AllocSink<'_, '_>) -> Result<Self> {
        let tokens = ParseTokens::compile(fmt, sink)?;
        Ok(Self { fmt, tokens })
    }

    /// Compile and validate an explicit format against `budget` at construction time.
    pub fn new_in_budget(fmt: &'a str, budget: &mut crate::MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let mut sink = scope.sink("strptime format tokens");
        let out = Self::new_in(fmt, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    /// Parse one value, interpreting a zone-less wall clock in `tz`, funded on `sink`.
    #[doc(hidden)]
    pub fn parse_in(
        &self,
        s: &str,
        tz: &Tz,
        errors: DatetimeParseErrors,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Option<i64>> {
        let mut parse_sink = sink.with_role("strptime parse");
        let res = match read_tokens(s, self.tokens.as_slice(), tz, &mut parse_sink)? {
            Ok(ns) => Ok(Some(ns)),
            Err(failure) => failure.finish(s, self.fmt, tz, errors, &mut parse_sink),
        };
        drop(parse_sink);
        res
    }

    /// Parse one value, interpreting a zone-less wall clock in `tz`.
    #[doc(hidden)]
    pub fn parse_in_budget(
        &self,
        s: &str,
        tz: &Tz,
        errors: DatetimeParseErrors,
        budget: &mut crate::MemoryBudget,
    ) -> Result<Option<i64>> {
        let mut scope = budget.scope();
        let mut sink = scope.sink("strptime parse");
        let res = self.parse_in(s, tz, errors, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(res)
    }

    /// Compile and validate an explicit format funded on an AR7 [`crate::budget::MemoryReservation`].
    #[doc(hidden)]
    pub fn new_funded(fmt: &'a str, res: &mut crate::budget::MemoryReservation) -> Result<StrptimeFunded<'a>> {
        let (inline, len) = validate_inline_tokens(fmt)?;
        let (heap, hold) = if len > INLINE_TOKENS {
            let mut vec = crate::budget::try_alloc_exact_vec::<Token<'a>>(len, res, "strptime format tokens")?;
            format::tokenize(fmt, &mut |token| vec.push(token)).expect("validated datetime format");
            let bytes = (vec.capacity() as u128).saturating_mul(std::mem::size_of::<Token<'a>>() as u128);
            let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, "strptime format tokens")?;
            (Some(vec), carved.into_hold_infallible())
        } else {
            (None, crate::budget::MemoryHold::empty())
        };
        Ok(StrptimeFunded { fmt, inline, len, heap, _hold: hold })
    }
}

/// AR7 reservation-funded compiled `strptime` parser.
pub struct StrptimeFunded<'a> {
    fmt: &'a str,
    inline: [Token<'a>; INLINE_TOKENS],
    len: usize,
    // Field order is load-bearing (AR7 §5.2): `heap` drops strictly before `_hold`.
    heap: Option<Vec<Token<'a>>>,
    _hold: crate::budget::MemoryHold,
}

impl<'a> StrptimeFunded<'a> {
    #[inline]
    fn tokens_slice(&self) -> &[Token<'a>] {
        match &self.heap {
            Some(heap) => heap.as_slice(),
            None => &self.inline[..self.len],
        }
    }

    /// Parse one text value, interpreting zone-less wall clocks in `tz`, funded on `res`.
    #[doc(hidden)]
    pub fn parse_funded(
        &self,
        text: &str,
        tz: &Tz,
        errors: DatetimeParseErrors,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<Option<i64>> {
        match read_tokens_funded(text, self.tokens_slice(), tz, res)? {
            Ok(ns) => Ok(Some(ns)),
            Err(failure) => failure.finish_funded(text, self.fmt, tz, errors, res),
        }
    }
}
