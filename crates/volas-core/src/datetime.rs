//! Datetime parsing / formatting for the `DatetimeIndex`. Storage is **UTC
//! epoch-ns**; per-frame display/matching tz lives in [`crate::tz`].

use crate::error::{Result, VolasError};
use crate::tz::Tz;

/// Nanoseconds per second.
pub const NS_PER_SEC: i64 = 1_000_000_000;
/// Seconds per standard 24-hour day.
pub const SECS_PER_DAY: i64 = 86_400;
/// Nanoseconds per standard 24-hour day.
pub const NS_PER_DAY: i64 = SECS_PER_DAY * NS_PER_SEC;

/// The reserved NumPy and pandas `NaT` encoding. A datetime column uses
/// validity for missing cells and excludes this integer from its instant range.
pub const NAT: i64 = i64::MIN;

/// The instant-axis range gate — the ONE rule every instant built from outside data
/// or from arithmetic passes: a datetime64[ns] instant lies in
/// `[i64::MIN + 1, i64::MAX]`. An overflowed computation (`None`) and a result on
/// the [`NAT`] sentinel both raise, so nothing wraps into a far-away instant,
/// saturates to the range edge, or becomes missing silently.
pub fn instant(ns: Option<i64>) -> Result<i64> {
    match ns {
        Some(v) if v != NAT => Ok(v),
        _ => Err(out_of_range()),
    }
}

/// [`instant`] for an exact wide intermediate (civil seconds × 10⁹ + fraction,
/// rounding arithmetic), so no step of the computation can wrap first.
pub fn instant_wide(ns: i128) -> Result<i64> {
    instant(i64::try_from(ns).ok())
}

/// Convert a civil wall clock with an exact UTC offset in nanoseconds east of UTC
/// into exact UTC epoch nanoseconds in wide arithmetic.
pub fn offset_wall_ns_exact(wall: &Civil, offset_ns: i64) -> i128 {
    wall.epoch_nanoseconds() - i128::from(offset_ns)
}

/// Convert a civil wall clock with a fixed UTC offset (seconds east of UTC)
/// into exact UTC epoch nanoseconds in wide arithmetic.
pub fn offset_wall_ns(wall: &Civil, offset_secs: i32) -> i128 {
    offset_wall_ns_exact(wall, i64::from(offset_secs) * NS_PER_SEC)
}

/// Convert a civil wall clock with a fixed UTC offset (seconds east of UTC)
/// into a validated UTC `datetime64[ns]` instant.
pub fn offset_wall_instant(wall: &Civil, offset_secs: i32) -> Result<i64> {
    instant_wide(offset_wall_ns(wall, offset_secs))
}

/// Combine normalized timedelta parts (`days`, `seconds`, `microseconds`,
/// `nanoseconds`) into exact nanoseconds using checked `i128` arithmetic.
pub fn duration_parts_to_ns(days: i128, seconds: i128, micros: i128, nanos: i128) -> Result<i128> {
    let total_secs = days
        .checked_mul(i128::from(SECS_PER_DAY))
        .and_then(|d| d.checked_add(seconds));
    let total_micros = total_secs
        .and_then(|s| s.checked_mul(1_000_000))
        .and_then(|us| us.checked_add(micros));
    let total_ns = total_micros
        .and_then(|us| us.checked_mul(1_000))
        .and_then(|ns| ns.checked_add(nanos));
    total_ns.ok_or_else(|| {
        VolasError::Overflow("the timedelta is outside the int64 nanosecond range".into())
    })
}

/// Validate a UTC offset timedelta (strictly under 24 hours in either direction)
/// and return its exact offset in nanoseconds east of UTC.
pub fn utc_offset_ns(days: i128, seconds: i128, micros: i128) -> Result<i64> {
    let ns = duration_parts_to_ns(days, seconds, micros, 0)
        .map_err(|_| VolasError::Value("a UTC offset must be under a day".into()))?;
    let day_ns = i128::from(NS_PER_DAY);
    if !((-day_ns + 1)..day_ns).contains(&ns) {
        return Err(VolasError::Value("a UTC offset must be under a day".into()));
    }
    Ok(ns as i64)
}

/// Validate a UTC offset timedelta (strictly under 24 hours, whole-second precision)
/// and return its offset in seconds east of UTC.
pub fn utc_offset_secs(days: i128, seconds: i128, micros: i128) -> Result<i32> {
    let ns = utc_offset_ns(days, seconds, micros)?;
    if ns % NS_PER_SEC != 0 {
        return Err(VolasError::Value(
            "a UTC offset with a sub-second part is not supported (volas offsets have second precision)".into(),
        ));
    }
    Ok((ns / NS_PER_SEC) as i32)
}

/// `ns + delta_ns` through the [`instant`] gate (offset / timedelta arithmetic).
pub fn shift(ns: i64, delta_ns: i64) -> Result<i64> {
    instant(ns.checked_add(delta_ns))
}

fn out_of_range() -> VolasError {
    VolasError::Overflow(
        "the instant is outside the datetime64[ns] range \
         (1677-09-21 00:12:43.145224193 .. 2262-04-11 23:47:16.854775807)"
            .into(),
    )
}

/// The span of `mult` × `unit_ns` nanoseconds (a frequency such as `'15min'`),
/// checked: a span past the i64 range raises instead of wrapping.
pub fn span_ns(mult: i64, unit_ns: i64) -> Result<i64> {
    mult.checked_mul(unit_ns).ok_or_else(|| {
        VolasError::Overflow(format!(
            "a frequency of {mult} × {unit_ns} ns exceeds the datetime64[ns] range"
        ))
    })
}

/// Why a datetime text parse or unit conversion failed: a syntactically valid
/// value exceeding the target's fixed-width range (`Overflow`), or malformed
/// text / invalid calendar or argument value (`Invalid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ParseFailure {
    Overflow { sub_ns: bool },
    Invalid,
}

pub(super) fn sub_nanosecond_precision_loss() -> VolasError {
    VolasError::PrecisionLoss(
        "fractional seconds beyond nanosecond precision (nonzero digits after the 9th fractional digit) cannot be represented in datetime64[ns]"
            .into(),
    )
}

/// Parse a pandas-style frequency spec (`"15min"`, `"D"`, `"h"`, `"T"`, `"s"`, …)
/// to a span in nanoseconds.
pub fn parse_freq_ns(spec: &str) -> Result<i64> {
    let f = spec.trim();
    let split = f.find(|c: char| !c.is_ascii_digit()).unwrap_or(f.len());
    let (mult_s, unit_s) = f.split_at(split);
    let unit_ns: i64 = match unit_s {
        "D" | "d" => NS_PER_DAY,
        "h" | "H" => 3_600 * NS_PER_SEC,
        "min" | "T" | "m" => 60 * NS_PER_SEC,
        "s" | "S" => NS_PER_SEC,
        "ms" => 1_000_000,
        "us" => 1_000,
        "ns" => 1,
        _ => {
            return Err(VolasError::Value(format!(
                "invalid frequency {spec:?} (use D/h/min/s/ms/us/ns with an optional multiple)"
            )));
        }
    };
    let mult: i64 = if mult_s.is_empty() {
        1
    } else {
        mult_s.parse().map_err(|err: std::num::ParseIntError| {
            if matches!(
                err.kind(),
                std::num::IntErrorKind::PosOverflow | std::num::IntErrorKind::NegOverflow
            ) {
                VolasError::Overflow(format!("frequency {spec:?} overflows the nanosecond range"))
            } else {
                VolasError::Value(format!("invalid frequency {spec:?}"))
            }
        })?
    };
    if mult <= 0 {
        return Err(VolasError::Value(format!("invalid frequency {spec:?}")));
    }
    span_ns(mult, unit_ns)
}

/// How [`round_wall`] picks a grid point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// The grid point at or before the value.
    Floor,
    /// The grid point at or after the value.
    Ceil,
    /// The nearest grid point; an exact midpoint goes to the even multiple.
    HalfEven,
}

/// Round the instant `ns` on the local `unit_ns` grid, then resolve the rounded
/// wall clock in `tz`. Preserves `NAT`; rejects a nonpositive step, a gap or
/// fold, or a result outside the instant range.
pub fn round_wall(ns: i64, tz: &Tz, unit_ns: i64, mode: Rounding) -> Result<i64> {
    let step = wall_step(unit_ns)?;
    if ns == NAT {
        return Ok(NAT);
    }
    round_on_grid(ns, tz, step, mode)
}

fn wall_step(unit_ns: i64) -> Result<i128> {
    if unit_ns <= 0 {
        return Err(VolasError::Value("a wall-clock rounding step must be positive".into()));
    }
    Ok(i128::from(unit_ns))
}

#[inline(always)]
fn round_on_grid(ns: i64, tz: &Tz, unit: i128, mode: Rounding) -> Result<i64> {
    let off = tz.offset_secs_at(ns) as i128 * NS_PER_SEC as i128;
    let wall = ns as i128 + off;
    let floor = wall.div_euclid(unit) * unit;
    let rounded = match mode {
        Rounding::Floor => floor,
        Rounding::Ceil if floor == wall => floor,
        Rounding::Ceil => floor + unit,
        Rounding::HalfEven => {
            let twice = (wall - floor) * 2;
            let odd = (floor / unit) % 2 != 0;
            if twice > unit || (twice == unit && odd) {
                floor + unit
            } else {
                floor
            }
        }
    };
    if let Tz::Named(_) = tz {
        let seconds = rounded.div_euclid(NS_PER_SEC as i128) as i64;
        let nanoseconds = rounded.rem_euclid(NS_PER_SEC as i128) as u32;
        tz.localize(Civil::from_epoch_seconds(seconds, nanoseconds))
    } else {
        instant_wide(rounded - off)
    }
}

/// Parse a timestamp string to **UTC** epoch nanoseconds. An **offset-aware**
/// string (RFC3339 `...+HH:MM` / `...Z`) is an absolute instant and converts
/// directly; a **naive** `YYYY-MM-DD[ HH:MM:SS]` string is interpreted as UTC.
pub fn parse_ns(s: &str) -> Result<i64> {
    parse_ns_in_tz(s, &Tz::Utc)
}

/// Whether datetime cell text spells the missing instant.
pub fn is_nat_text(text: &str) -> bool {
    text.trim().eq_ignore_ascii_case("NaT")
}

/// Parse datetime cell text, including NaT. A scalar instant or label uses
/// [`parse_ns_in_tz`] because it must name a present instant.
pub fn parse_cell_ns_in_tz(text: &str, tz: &Tz) -> Result<i64> {
    if is_nat_text(text) { Ok(NAT) } else { parse_ns_in_tz(text, tz) }
}

/// Where an instant written as text falls on the nanosecond grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextInstant {
    Exact(i64),
    Between { floor: i64, ceil: i64 },
    /// Strictly between the NaT encoding and the first legal instant.
    BeforeFirst,
    /// Strictly between the last legal instant and the next grid point.
    AfterLast,
}

/// Reduced comparison against a nanosecond datetime column for a [`TextInstant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextInstantCmp {
    /// Compare column instants against `ns` using the reduced [`crate::CmpOp`].
    Exact(crate::CmpOp, i64),
    /// Constant boolean outcome for every present cell (`==` is `false`, `!=` is `true` for sub-ns instants).
    Const(bool),
}

impl TextInstant {
    fn from_floor(floor: i128, sub_ns: bool) -> Result<Self> {
        if !sub_ns {
            return instant_wide(floor).map(Self::Exact);
        }
        if floor == i128::from(NAT) {
            return Ok(Self::BeforeFirst);
        }
        let floor = instant_wide(floor)?;
        if floor == i64::MAX {
            return Ok(Self::AfterLast);
        }
        Ok(Self::Between { floor, ceil: floor + 1 })
    }

    /// Return the exact nanosecond instant, if there is one.
    pub fn exact(self) -> Option<i64> {
        match self {
            Self::Exact(ns) => Some(ns),
            _ => None,
        }
    }

    /// Inclusive slice start bound: first legal nanosecond `>= T`.
    pub fn slice_start_ns(self) -> Option<i64> {
        match self {
            Self::Exact(ns) => Some(ns),
            Self::Between { ceil, .. } => Some(ceil),
            Self::BeforeFirst => Some(NAT + 1),
            Self::AfterLast => None,
        }
    }

    /// Inclusive slice end bound: last legal nanosecond `<= T`.
    pub fn slice_end_ns(self) -> Option<i64> {
        match self {
            Self::Exact(ns) => Some(ns),
            Self::Between { floor, .. } => Some(floor),
            Self::BeforeFirst => None,
            Self::AfterLast => Some(i64::MAX),
        }
    }

    /// Reduce a comparison `col <op> self` against the legal nanosecond grid.
    pub fn cmp_target(self, op: crate::CmpOp) -> TextInstantCmp {
        use crate::CmpOp::*;
        use TextInstantCmp::{Const, Exact};
        if let Some(ns) = self.exact() {
            return Exact(op, ns);
        }
        match op {
            Eq => Const(false),
            Ne => Const(true),
            Ge | Gt => match self {
                Self::BeforeFirst => Const(true),
                _ => self.slice_start_ns().map_or(Const(false), |ns| Exact(Ge, ns)),
            },
            Le | Lt => match self {
                Self::AfterLast => Const(true),
                _ => self.slice_end_ns().map_or(Const(false), |ns| Exact(Le, ns)),
            },
        }
    }
}

/// Locate an exact instant, a point between legal nanoseconds, or a point in
/// either adjacent band ([`TextInstant::BeforeFirst`] or [`TextInstant::AfterLast`]).
pub fn locate_ns_in_tz(s: &str, tz: &Tz) -> Result<TextInstant> {
    let (floor, sub_ns) = parse_text_floor(s, tz, false)?;
    TextInstant::from_floor(floor, sub_ns)
}

fn parse_text_floor(s: &str, tz: &Tz, exact: bool) -> Result<(i128, bool)> {
    let s = s.trim();
    let range_error = |sub_ns| {
        if exact {
            require_whole_nanoseconds(sub_ns)?;
        }
        let (preview, suffix) = text_preview(s);
        Err(text_range_error(format_args!("{preview:?}{suffix}")))
    };
    match parse_offset_aware(s) {
        Ok((wall, offset)) => return Ok((wall.offset_floor(offset), wall.sub_ns)),
        Err(ParseFailure::Overflow { sub_ns }) => return range_error(sub_ns),
        Err(ParseFailure::Invalid) => {}
    }
    match parse::naive_wall(s) {
        Ok(wall) => return Ok((tz.localize_text_floor(wall.civil, wall.carry)?, wall.sub_ns)),
        Err(ParseFailure::Overflow { sub_ns }) => return range_error(sub_ns),
        Err(ParseFailure::Invalid) => {}
    }
    // A bare time-of-day ("09:30" / "09:30:15") means *today* at that wall-clock
    // (pandas `Timestamp('09:00')` parity) — today as seen in `tz`.
    if let Ok((h, mi, sec, nano, sub_ns)) = parse::time_parts(s, false) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as i64);
        let today = tz.wall(now);
        let wall = today.with_time(h, mi, sec.min(59), nano).expect("a parsed time is valid");
        return Ok((tz.localize_text_floor(wall, i64::from(sec == 60) * NS_PER_SEC)?, sub_ns));
    }
    let (preview, suffix) = text_preview(s);
    Err(VolasError::Value(format!("could not parse datetime {preview:?}{suffix}")))
}

/// Like [`parse_ns`], but a **naive** string is interpreted in `tz` (then stored
/// as UTC). An **offset-aware** string is already absolute, so `tz` is ignored.
/// A `Value` error for text that is not a datetime (or a wall clock `tz` skips /
/// repeats); an `Overflow` error for an instant outside the datetime64[ns] range;
/// a `PrecisionLoss` error for nonzero fractional digits beyond nanoseconds.
pub fn parse_ns_in_tz(s: &str, tz: &Tz) -> Result<i64> {
    let (floor, sub_ns) = parse_text_floor(s, tz, true)?;
    exact_text_instant(floor, sub_ns)
}

fn exact_text_instant(floor: i128, sub_ns: bool) -> Result<i64> {
    require_whole_nanoseconds(sub_ns)?;
    instant_wide(floor)
}

fn require_whole_nanoseconds(sub_ns: bool) -> Result<()> {
    if sub_ns {
        return Err(sub_nanosecond_precision_loss());
    }
    Ok(())
}

fn text_range_error(text: std::fmt::Arguments<'_>) -> VolasError {
    VolasError::Overflow(format!("{text} is outside the datetime64[ns] range"))
}

fn text_preview(text: &str) -> (&str, &'static str) {
    // Leave room for the diagnostic around the preview even when characters escape.
    let mut escaped_bytes = 0;
    for (count, (offset, ch)) in text.char_indices().enumerate() {
        escaped_bytes += ch.escape_debug().map(char::len_utf8).sum::<usize>();
        if count == 64 || escaped_bytes > 448 {
            return (&text[..offset], "...");
        }
    }
    (text, "")
}

/// The fixed offset (seconds east of UTC) carried by an **offset-aware** string,
/// or `None` for a naive one — so a constructor can keep the zone the user wrote
/// (`'... 09:00:00+08:00'` stays a +08:00-zoned instant).
pub fn offset_suffix_secs(s: &str) -> Option<i32> {
    parse_offset_aware(s.trim()).ok().map(|(_, offset)| offset)
}

/// Parse an **offset-aware** string: a wall clock in one of the naive forms, then
/// (after an optional space) `Z` or a UTC offset in the one offset grammar
/// (`±HH`, `±HHMM[SS]`, `±HH:MM[:SS]` — every form [`format_offset`] writes, so a
/// second-precision offset round-trips). The wall clock and the offset in seconds.
///
/// [`format_offset`]: crate::tz::format_offset
fn parse_offset_aware(s: &str) -> std::result::Result<(parse::ParsedWall, i32), ParseFailure> {
    if let Some(rest) = s.strip_suffix(['Z', 'z']) {
        return parse::naive_wall(rest.trim_end()).map(|wall| (wall, 0));
    }
    // The last sign splits the text: what precedes it must be a complete wall clock
    // (a date's own dash never leaves one — `2024-01` is no date), what follows an offset.
    let at = s.rfind(['+', '-']).ok_or(ParseFailure::Invalid)?;
    let offset = crate::tz::parse_offset_seconds(&s[at..]).ok_or(ParseFailure::Invalid)?;
    let wall = parse::naive_wall(s[..at].trim_end())?;
    Ok((wall, offset))
}

mod units;
#[doc(hidden)]
pub use units::epoch_float_to_ns;
pub use units::{
    datetime64_to_ns, epoch_text_to_ns, epoch_value_to_ns,
    rescale_exact, timedelta64_to_ns, Datetime64Comparison, EpochUnit, TimeUnit,
};
/// Civil UTC parts `(year, month, day, hour, minute, second)` of the instant `ns`
/// (see [`Tz::civil_parts`]). `NaT` has no civil date: callers that produce
/// user-visible output keep it out — the string layer renders it as `"NaT"` (see
/// [`format_ns`] / [`strftime`]).
pub fn civil_parts(ns: i64) -> (i64, i64, i64, i64, i64, i64) {
    Tz::Utc.civil_parts(ns)
}

/// Continuous count of days from the Unix epoch (`1970-01-01` = 0) for a VALID
/// civil date — the basis for continuous, month-independent week / multi-day
/// buckets. `1970-01-01` is a Thursday, so a Monday-anchored week index is
/// `(days_from_civil(y, mo, d) + 3).div_euclid(7)`. Callers pass the parts of a
/// decomposed instant; an invalid date is a broken invariant and panics, never a
/// silent epoch day.
pub fn days_from_civil(y: i64, mo: i64, d: i64) -> i64 {
    civil::checked_days_from_civil(y, mo, d)
        .expect("days_from_civil takes the parts of a valid civil date")
}

/// The civil date for a continuous epoch-day count — the inverse of
/// [`days_from_civil`], used to map a multi-day bucket index back to the bucket's
/// first calendar day (the period-start label of Day3 / Week1 bars).
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    civil::civil_from_days(days)
}

/// Decimal groups used to display epoch nanoseconds without rounding.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FractionalSeconds {
    /// Whole seconds, with no fractional suffix.
    Seconds,
    /// Three fractional digits.
    Milliseconds,
    /// Six fractional digits.
    Microseconds,
    /// Nine fractional digits.
    Nanoseconds,
}

impl FractionalSeconds {
    /// The smallest display precision preserving `ns`. NaT has no fraction.
    pub fn for_instant(ns: i64) -> Self {
        if ns == NAT || ns % NS_PER_SEC == 0 {
            Self::Seconds
        } else if ns % 1_000_000 == 0 {
            Self::Milliseconds
        } else if ns % 1_000 == 0 {
            Self::Microseconds
        } else {
            Self::Nanoseconds
        }
    }

    fn write(self, formatter: &mut impl std::fmt::Write, nsub: u32) -> std::fmt::Result {
        match self {
            Self::Seconds => Ok(()),
            Self::Milliseconds => write!(formatter, ".{:03}", nsub / 1_000_000),
            Self::Microseconds => write!(formatter, ".{:06}", nsub / 1_000),
            Self::Nanoseconds => write!(formatter, ".{nsub:09}"),
        }
    }
}

/// Format epoch nanoseconds as `YYYY-MM-DD HH:MM:SS[.fff[fff[fff]]]` (UTC,
/// naive). Sub-second precision is preserved.
pub fn format_ns(ns: i64) -> String {
    let mut text = String::with_capacity(35);
    write_ns(&mut text, ns).expect("writing to a String");
    text
}

/// Write [`format_ns`]'s text for `ns` into `f`, allocating nothing of its own
/// (a payload count or a reused buffer).
pub fn write_ns(f: &mut impl std::fmt::Write, ns: i64) -> std::fmt::Result {
    if ns == NAT {
        return f.write_str("NaT");
    }
    let civil = Civil::from_epoch_seconds(ns.div_euclid(NS_PER_SEC), ns.rem_euclid(NS_PER_SEC) as u32);
    civil.write_wall(f, FractionalSeconds::for_instant(ns))
}

/// Format UTC wall time using at least the requested column precision.
pub fn format_ns_with_fraction(ns: i64, precision: FractionalSeconds) -> String {
    format_wall(ns, 0, precision.max(FractionalSeconds::for_instant(ns)))
}

fn format_wall(ns: i64, offset: i32, precision: FractionalSeconds) -> String {
    if ns == NAT {
        return "NaT".to_owned();
    }
    let civil = Civil::from_epoch_seconds(
        ns.div_euclid(NS_PER_SEC) + i64::from(offset),
        ns.rem_euclid(NS_PER_SEC) as u32,
    );
    let mut text = String::with_capacity(35);
    civil.write_wall(&mut text, precision).expect("writing to a String");
    text
}

/// Format epoch nanoseconds as the wall-clock
/// `YYYY-MM-DD HH:MM:SS[.fff[fff[fff]]]` in `tz` (the human/string form; bulk
/// numpy export stays UTC). Sub-second precision is preserved like [`format_ns`].
pub fn format_ns_tz(ns: i64, tz: &Tz) -> String {
    format_wall(ns, tz.offset_secs_at(ns), FractionalSeconds::for_instant(ns))
}

/// The wall-clock civil parts `(year, month, day, hour, minute, second)` of the
/// instant `ns` in `tz` ([`Tz::civil_parts`]).
pub fn civil_parts_tz(ns: i64, tz: &Tz) -> (i64, i64, i64, i64, i64, i64) {
    tz.civil_parts(ns)
}

/// The wall clock of `ns` in `tz` as `YYYY-MM-DD HH:MM:SS[.f]`, followed by the
/// instant's UTC offset (`±HH:MM[:SS]`) when `tz` is aware — the text form that
/// identifies the instant on its own (a DST-repeated wall clock stays two distinct
/// rows), as pandas writes an aware index to CSV. A naive `tz` has no suffix.
pub fn format_ns_offset(ns: i64, tz: &Tz) -> String {
    format_offset_wall(ns, tz, FractionalSeconds::for_instant(ns), ":")
}

/// Format a scalar timestamp with six or nine fractional digits when needed.
/// Aware text includes its UTC offset, compact for the object representation.
pub fn format_timestamp(ns: i64, tz: &Tz, compact_offset: bool) -> String {
    let precision = match FractionalSeconds::for_instant(ns) {
        FractionalSeconds::Milliseconds => FractionalSeconds::Microseconds,
        other => other,
    };
    format_offset_wall(ns, tz, precision, if compact_offset { "" } else { ":" })
}

fn format_offset_wall(ns: i64, tz: &Tz, precision: FractionalSeconds, separator: &str) -> String {
    let offset = tz.offset_secs_at(ns);
    let mut wall = format_wall(ns, offset, precision);
    if ns != NAT && tz.is_aware() {
        crate::tz::write_offset(offset, separator, &mut wall);
    }
    wall
}

/// Format an instant as an ISO-8601 wall-clock string with date/time separator
/// `sep` (e.g. `'T'`), including the UTC offset suffix when `tz` is aware.
pub fn isoformat_ns(epoch_ns: i64, tz: &Tz, sep: char) -> Result<String> {
    if epoch_ns == NAT {
        return Ok("NaT".to_owned());
    }
    let offset = tz.offset_secs_at(epoch_ns);
    if offset.unsigned_abs() > crate::tz::MAX_ABS_OFFSET_SECS as u32 {
        return Err(VolasError::Value(format!(
            "a UTC offset of {offset} s is not under a day"
        )));
    }
    let c = tz.civil(epoch_ns);
    let subsec = epoch_ns.rem_euclid(NS_PER_SEC);
    let mut out = String::with_capacity(35);
    use std::fmt::Write;
    write!(
        out,
        "{:04}-{:02}-{:02}{sep}{:02}:{:02}:{:02}",
        c.year(),
        c.month(),
        c.day(),
        c.hour(),
        c.minute(),
        c.second()
    )
    .expect("writing to a String");
    if subsec != 0 {
        if subsec % 1_000 == 0 {
            write!(out, ".{:06}", subsec / 1_000).expect("writing to a String");
        } else {
            write!(out, ".{subsec:09}").expect("writing to a String");
        }
    }
    if tz.is_aware() {
        crate::tz::write_offset(offset, ":", &mut out);
    }
    Ok(out)
}

/// The ISO calendar triple `(iso_year, iso_week, iso_weekday)` for `epoch_ns` in `tz`.
pub fn isocalendar_ns(epoch_ns: i64, tz: &Tz) -> (i32, u8, u8) {
    let (year, week, weekday) = tz.civil(epoch_ns).iso_calendar();
    (year as i32, week as u8, weekday as u8)
}

/// The English weekday name (e.g. `"Monday"`) for `epoch_ns` in `tz`.
pub fn day_name_ns(epoch_ns: i64, tz: &Tz) -> &'static str {
    format::WEEKDAYS[tz.civil(epoch_ns).weekday() as usize]
}

/// The English month name (e.g. `"June"`) for `epoch_ns` in `tz`.
pub fn month_name_ns(epoch_ns: i64, tz: &Tz) -> &'static str {
    format::MONTHS[(tz.civil(epoch_ns).month() - 1) as usize]
}

/// Format the instant `ns` as its wall clock in `tz` with a Python / pandas
/// `strftime` `fmt`, keeping every field of the instant: `%f` is the 6-digit
/// microsecond (Python's meaning), `%s` the real epoch second, `%z` / `%:z` the
/// offset at the instant (second precision when it has seconds) and `%Z` its zone
/// name — both empty for a naive `tz`, like pandas. An invalid or unformattable
/// format is a `Value` error, never a panic.
pub fn strftime(ns: i64, tz: &Tz, fmt: &str) -> Result<String> {
    Strftime::new(fmt).format(ns, tz)
}

/// Parse `s` with an explicit `strptime`-style `fmt` to **UTC** epoch ns, honoring
/// every field the format parses: an offset (`%z` / `%:z` / …) makes the text an
/// absolute instant, exactly like an offset-aware string on the unformatted path
/// ([`parse_ns`]); without one the wall-clock is read as UTC. Time fields the format
/// omits default to zero (`strptime` semantics: a date-only format is midnight, an
/// hour-only one is on the hour). `%Z` (a zone *name*) is rejected rather than
/// silently skipped — an abbreviation does not identify a zone. A `Value` error when `s` does not
/// match `fmt`.
pub fn parse_ns_format(s: &str, fmt: &str) -> Result<i64> {
    Strptime::new(fmt).parse(s, &Tz::Utc)
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use super::*;

    #[test]
    fn datetime64_comparison_handles_counts_that_cannot_be_scaled() {
        for unit in ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"] {
            let grid = Datetime64Comparison::new(0, unit, i64::MAX).unwrap();
            assert_eq!(grid.compare(i64::MIN + 1), Some(Ordering::Greater));
            assert_eq!(grid.compare(0), Some(Ordering::Equal));
            assert_eq!(grid.compare(i64::MAX), Some(Ordering::Less));
            assert_eq!(grid.compare(NAT), None);
        }
    }

    #[test]
    fn datetime64_comparison_respects_calendar_boundaries_and_multiples() {
        let month_start = parse_ns("1969-10-01").unwrap();
        let hours_later = parse_ns("1969-10-01 03:00:00").unwrap();
        let compare = |ns, unit, count, raw| {
            Datetime64Comparison::new(ns, unit, count).unwrap().compare(raw)
        };
        assert_eq!(compare(month_start, "M", 3, -1), Some(Ordering::Equal));
        assert_eq!(compare(hours_later, "M", 3, -1), Some(Ordering::Greater));
        assert_eq!(compare(month_start, "M", 2, -1), Some(Ordering::Less));
        assert_eq!(compare(month_start, "Y", 1, -1), Some(Ordering::Greater));
        assert_eq!(compare(month_start, "Y", 2, -1), Some(Ordering::Greater));
        assert_eq!(compare(0, "Y", 2, 0), Some(Ordering::Equal));
    }

    #[test]
    fn datetime64_comparison_rejects_an_invalid_grid() {
        assert!(matches!(Datetime64Comparison::new(0, "s", 0), Err(VolasError::Value(_))));
        assert!(matches!(Datetime64Comparison::new(0, "invalid", 1), Err(VolasError::Value(_))));
    }

    #[test]
    fn datetime64_batch_comparison_agrees_at_every_threshold_edge() {
        use crate::column::CmpOp::*;
        let values = [NAT, NAT + 1, -2, -1, 0, 1, 2, i64::MAX];
        for (ns, unit, count) in [(0, "ns", 1), (-1, "ns", 2), (NAT + 1, "as", 1), (i64::MAX, "as", 1)] {
            let grid = Datetime64Comparison::new(ns, unit, count).unwrap();
            for op in [Eq, Ne, Lt, Le, Gt, Ge] {
                let expected: Vec<bool> = values.iter().map(|&raw| {
                    grid.compare(raw).map_or(op == Ne, |order| op.matches(order))
                }).collect();
                assert_eq!(grid.compare_values(values.into_iter(), op).unwrap(), expected);
            }
        }
        // Every arm allocates fallibly: both collect_rows and repeat_rows arms
        // return VolasError::Memory when allocation fails.
        let on_grid = Datetime64Comparison::new(0, "ns", 1).unwrap();
        let off_grid = Datetime64Comparison::new(-1, "ns", 2).unwrap();
        for (grid, op) in [
            (&on_grid, Eq), (&off_grid, Eq), (&off_grid, Ne), (&on_grid, Ne),
            (&on_grid, Le), (&on_grid, Lt), (&on_grid, Ge), (&on_grid, Gt),
        ] {
            let _g = crate::materialization::fail_next_alloc_vec(0);
            assert!(matches!(grid.compare_values(values.into_iter(), op), Err(VolasError::Memory(_))));
        }
    }
}

pub mod civil;
mod format;
pub use format::Strftime;
pub use parse::Strptime;
mod parse;
pub use civil::Civil;

#[cfg(test)]
mod tests_civil;

#[cfg(test)]
mod tests_gate;

#[cfg(test)]
mod tests_text;

#[cfg(test)]
mod tests_format;
