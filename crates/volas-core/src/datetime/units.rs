use std::cmp::Ordering;

use volas_numeric::ieee::finite_parts;

use crate::ops::CmpOp;
use crate::error::{Result, VolasError};

use super::{civil, instant_wide, out_of_range, text_preview, Civil, NAT, NS_PER_SEC};

const AS_PER_SEC: u128 = 1_000_000_000_000_000_000;
const AS_PER_NS: u128 = 1_000_000_000;
const AS_PER_DAY: u128 = 86_400 * AS_PER_SEC;

/// Unit of an epoch value accepted by datetime ingestion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpochUnit {
    Seconds,
    Milliseconds,
    Microseconds,
    Nanoseconds,
}

impl EpochUnit {
    const ALL: [Self; 4] = [
        Self::Seconds, Self::Milliseconds, Self::Microseconds, Self::Nanoseconds,
    ];

    pub fn parse(unit: &str) -> Result<Self> {
        Self::from_symbol(unit).ok_or_else(|| {
            VolasError::Value(format!(
                "unknown epoch unit {unit:?} (use \"s\" / \"ms\" / \"us\" / \"ns\")"
            ))
        })
    }

    fn from_symbol(unit: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|value| value.as_str() == unit)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Seconds => "s",
            Self::Milliseconds => "ms",
            Self::Microseconds => "us",
            Self::Nanoseconds => "ns",
        }
    }

    pub(super) const fn scale(self) -> i128 {
        match self {
            Self::Seconds => NS_PER_SEC as i128,
            Self::Milliseconds => 1_000_000,
            Self::Microseconds => 1_000,
            Self::Nanoseconds => 1,
        }
    }

    pub(crate) fn integer_to_ns(self, value: i64) -> Result<i64> {
        scale_integer_epoch(value, self.scale())
            .map_err(|_| epoch_out_of_range(value, self.as_str()))
    }

    const fn time_unit(self) -> TimeUnit {
        TimeUnit::Fixed(self.scale() as u128 * AS_PER_NS)
    }
}

/// A NumPy `datetime64` / `timedelta64` time unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeUnit {
    /// Fixed-length unit measured in attoseconds (10⁻¹⁸ s).
    Fixed(u128),
    /// Calendar unit measured in months (`"Y"` = 12, `"M"` = 1).
    Calendar(u128),
}

impl TimeUnit {
    /// Nanosecond unit (`"ns"`).
    pub const NANOSECOND: Self = EpochUnit::Nanoseconds.time_unit();
    /// Microsecond unit (`"us"`).
    pub const MICROSECOND: Self = EpochUnit::Microseconds.time_unit();
    /// Millisecond unit (`"ms"`).
    pub const MILLISECOND: Self = EpochUnit::Milliseconds.time_unit();
    /// Second unit (`"s"`).
    pub const SECOND: Self = EpochUnit::Seconds.time_unit();
    /// Day unit (`"D"`).
    pub const DAY: Self = Self::Fixed(AS_PER_DAY);

    /// Parse a NumPy time unit symbol (`"Y"`, `"M"`, `"W"`, `"D"`, `"h"`, `"m"`,
    /// `"s"`, `"ms"`, `"us"` / `"μs"`, `"ns"`, `"ps"`, `"fs"`, `"as"`).
    pub fn parse(unit: &str) -> Option<Self> {
        Some(match unit {
            "Y" => Self::Calendar(12),
            "M" => Self::Calendar(1),
            "W" => Self::Fixed(604_800 * AS_PER_SEC),
            "D" => Self::DAY,
            "h" => Self::Fixed(3_600 * AS_PER_SEC),
            "m" => Self::Fixed(60 * AS_PER_SEC),
            "μs" => Self::MICROSECOND,
            "ps" => Self::Fixed(1_000_000),
            "fs" => Self::Fixed(1_000),
            "as" => Self::Fixed(1),
            _ => return EpochUnit::from_symbol(unit).map(EpochUnit::time_unit),
        })
    }

    /// Whether this unit is a calendar unit (`Y` or `M`).
    pub fn is_calendar(self) -> bool {
        matches!(self, Self::Calendar(_))
    }

    /// Canonical spelling (`"s"`, `"ms"`, `"us"`, `"ns"`) for an epoch unit.
    pub const fn epoch_unit_str(self) -> Option<&'static str> {
        let Self::Fixed(atto) = self else { return None };
        let mut i = 0;
        while i < EpochUnit::ALL.len() {
            let epoch = EpochUnit::ALL[i];
            if atto == epoch.scale() as u128 * AS_PER_NS {
                return Some(epoch.as_str());
            }
            i += 1;
        }
        None
    }

    /// Whole nanoseconds per unit for fixed units at or coarser than nanoseconds.
    pub const fn ns_per_unit(self) -> Option<i128> {
        match self {
            Self::Fixed(atto) if atto >= AS_PER_NS && atto % AS_PER_NS == 0 => {
                Some((atto / AS_PER_NS) as i128)
            }
            _ => None,
        }
    }

    /// Choose a generic NumPy scalar `(count, unit_name)` for an exact nanosecond
    /// count: prefers `"us"` when `total_ns` is a whole microsecond count fitting
    /// in non-NaT `i64`, otherwise `"ns"` if it fits in non-NaT `i64`.
    pub fn choose_generic_ns_unit(total_ns: i128) -> Option<(i64, &'static str)> {
        if total_ns % 1_000 == 0 {
            if let Ok(us) = i64::try_from(total_ns / 1_000) {
                if us != NAT {
                    return Some((us, EpochUnit::Microseconds.as_str()));
                }
            }
        }
        if let Ok(ns) = i64::try_from(total_ns) {
            if ns != NAT {
                return Some((ns, EpochUnit::Nanoseconds.as_str()));
            }
        }
        None
    }

    /// Rational `(numerator, denominator)` number of nanoseconds for a fixed unit.
    fn ns_ratio(self) -> Option<(i128, i128)> {
        match self {
            Self::Fixed(atto) => {
                let g = gcd_u128(atto, AS_PER_NS);
                Some(((atto / g) as i128, (AS_PER_NS / g) as i128))
            }
            Self::Calendar(_) => None,
        }
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn parse_unit_and_step(unit: &str, count: i64) -> Result<(TimeUnit, u128)> {
    let parsed = TimeUnit::parse(unit)
        .ok_or_else(|| VolasError::Value(format!("unsupported time unit {unit:?}")))?;
    if count <= 0 {
        return Err(VolasError::Value(format!("a time unit multiple must be positive, got {count}")));
    }
    Ok((parsed, count as u128))
}

/// Convert `count * (src_unit * src_step)` into `(dst_unit * dst_step)` with exact
/// coprime-fraction arithmetic. Divisibility is checked before range so non-dividing
/// steps (e.g. `3s -> 2s`) classify as `PrecisionLoss`, while range overflow or hitting
/// `i64::MIN` (`NaT`) classifies as `Overflow`.
fn check_scaled_exact(
    count: i128,
    src_unit: u128,
    src_step: u128,
    dst_unit: u128,
    dst_step: u128,
    message: impl FnOnce() -> String,
) -> Result<i64> {
    if count == 0 {
        return Ok(0);
    }
    let g1 = gcd_u128(src_unit, dst_unit);
    let (mut u_num, mut u_den) = (src_unit / g1, dst_unit / g1);
    let g2 = gcd_u128(src_step, dst_step);
    let (mut s_num, mut s_den) = (src_step / g2, dst_step / g2);
    let g3 = gcd_u128(u_num, s_den);
    u_num /= g3;
    s_den /= g3;
    let g4 = gcd_u128(s_num, u_den);
    s_num /= g4;
    u_den /= g4;

    let Some(den) = u_den.checked_mul(s_den) else {
        return Err(VolasError::PrecisionLoss(message()));
    };
    let mag = count.unsigned_abs();
    if !mag.is_multiple_of(den) {
        return Err(VolasError::PrecisionLoss(message()));
    }
    let q = mag / den;
    let Some(num) = u_num.checked_mul(s_num) else {
        return Err(VolasError::Overflow(message()));
    };
    let Some(target_mag) = q.checked_mul(num) else {
        return Err(VolasError::Overflow(message()));
    };
    // Valid non-NaT i64 range is [i64::MIN + 1, i64::MAX], symmetric with max magnitude i64::MAX.
    if target_mag > i64::MAX as u128 {
        return Err(VolasError::Overflow(message()));
    }
    let signed = if count < 0 { -(target_mag as i64) } else { target_mag as i64 };
    Ok(signed)
}

/// Single owner of time-unit exactness classification across input ingestion and
/// export for both `datetime64` and `timedelta64` values.
///
/// - A sub-unit remainder (including non-dividing steps such as `3s -> 2s` or
///   non-boundary calendar instants) returns `VolasError::PrecisionLoss`.
/// - A value outside `[i64::MIN + 1, i64::MAX]` returns `VolasError::Overflow`.
/// - Converting between calendar (`Y`/`M`) and fixed units for a duration
///   (`is_duration == true`) returns `VolasError::DType`.
pub fn rescale_exact(
    count: i128,
    src_unit: TimeUnit,
    src_step: u128,
    dst_unit: TimeUnit,
    dst_step: u128,
    is_duration: bool,
    message: impl Fn() -> String,
) -> Result<i64> {
    if src_step == 0 || dst_step == 0 {
        return Err(VolasError::Value("a time unit multiple must be positive".into()));
    }
    match (src_unit, dst_unit) {
        (TimeUnit::Fixed(su), TimeUnit::Fixed(du))
        | (TimeUnit::Calendar(su), TimeUnit::Calendar(du)) => {
            check_scaled_exact(count, su, src_step, du, dst_step, message)
        }
        (TimeUnit::Fixed(_), TimeUnit::Calendar(_))
        | (TimeUnit::Calendar(_), TimeUnit::Fixed(_))
            if is_duration =>
        {
            Err(VolasError::DType(format!(
                "cannot convert between calendar and fixed timedelta units: {}",
                message()
            )))
        }
        (TimeUnit::Fixed(su), TimeUnit::Calendar(du)) => {
            let days = check_scaled_exact(count, su, src_step, AS_PER_DAY, 1, &message)?;
            let (year, month, day) = civil::civil_from_days(days);
            if du == 12 {
                if month != 1 || day != 1 {
                    return Err(VolasError::PrecisionLoss(message()));
                }
                let years = i128::from(year) - 1970;
                check_scaled_exact(years, 1, 1, 1, dst_step, message)
            } else {
                if day != 1 {
                    return Err(VolasError::PrecisionLoss(message()));
                }
                let months = (i128::from(year) - 1970) * 12 + (i128::from(month) - 1);
                check_scaled_exact(months, 1, 1, 1, dst_step, message)
            }
        }
        (TimeUnit::Calendar(su), TimeUnit::Fixed(du)) => {
            let total_months = count
                .checked_mul(su as i128)
                .and_then(|m| i128::try_from(src_step).ok().and_then(|s| m.checked_mul(s)))
                .ok_or_else(|| VolasError::Overflow(message()))?;
            let year = 1970_i128
                .checked_add(total_months.div_euclid(12))
                .and_then(|y| i64::try_from(y).ok())
                .ok_or_else(|| VolasError::Overflow(message()))?;
            let month = total_months.rem_euclid(12) as i64 + 1;
            let days = civil::checked_days_from_civil(year, month, 1)
                .ok_or_else(|| VolasError::Overflow(message()))?;
            check_scaled_exact(i128::from(days), AS_PER_DAY, 1, du, dst_step, message)
        }
    }
}

/// A NumPy `datetime64[count unit]` value (not `NaT`) as an instant: fixed units
/// scale exactly, the calendar units `Y` / `M` count years / months from 1970;
/// the result passes the [`instant`] gate.
pub fn datetime64_to_ns(value: i64, unit: &str, count: i64) -> Result<i64> {
    let (src_unit, src_step) = parse_unit_and_step(unit, count)?;
    rescale_exact(
        i128::from(value),
        src_unit,
        src_step,
        TimeUnit::NANOSECOND,
        1,
        false,
        || format!("{value} × {count}{unit} is not a whole number of nanoseconds"),
    )
    .map_err(|err| match err {
        VolasError::Overflow(_) => out_of_range(),
        other => other,
    })
}

/// Compare one stored instant with raw NumPy datetime64 counts, even if the
/// counts denote instants outside the storage range or between nanoseconds.
/// Project the stored instant onto the operand's grid once. Scaling the raw
/// counts in the other direction could overflow even i128 for coarse units.
pub struct Datetime64Comparison {
    floor: i64,
    on_floor: Ordering,
}

impl Datetime64Comparison {
    pub fn new(ns: i64, unit: &str, count: i64) -> Result<Self> {
        let (parsed, step) = parse_unit_and_step(unit, count)?;
        let count = step as i128;
        let (numerator, denominator, on_boundary) = match parsed {
            TimeUnit::Calendar(months_per_unit) => {
                let date = Civil::from_epoch_ns(ns);
                let months = i128::from(date.year() - 1970) * 12 + i128::from(date.month() - 1);
                let at_month_start = date.day() == 1 && ns.rem_euclid(86_400 * NS_PER_SEC) == 0;
                (months, count * months_per_unit as i128, at_month_start)
            }
            TimeUnit::Fixed(_) => {
                let (num, den) = parsed.ns_ratio().expect("fixed unit has nanosecond ratio");
                (i128::from(ns) * den, count * num, true)
            }
        };
        let wide_floor = numerator.div_euclid(denominator);
        // No present raw value lies past these bounds. Preserve the exact
        // order at the clamped endpoint and use native-width comparisons.
        let floor = wide_floor.clamp(i128::from(NAT + 1), i128::from(i64::MAX)) as i64;
        let on_floor = match wide_floor.cmp(&i128::from(floor)) {
            Ordering::Equal if !on_boundary || numerator.rem_euclid(denominator) != 0 => Ordering::Greater,
            order => order,
        };
        Ok(Self { floor, on_floor })
    }

    /// The stored instant's order relative to the count, or no order for NaT.
    #[inline]
    pub fn compare(&self, raw: i64) -> Option<Ordering> {
        (raw != NAT).then(|| self.floor.cmp(&raw).then(self.on_floor))
    }

    /// Compare the stored instant with every count. Resolve the predicate once
    /// so the element loops contain only integer tests and boolean stores.
    /// The counts are read once, in order, where they are (no copy of them is made).
    pub fn compare_values(&self, counts: impl ExactSizeIterator<Item = i64>, op: CmpOp) -> Result<Vec<bool>> {
        use CmpOp::*;
        let floor = self.floor;
        let on_floor = op.matches(self.on_floor);
        let mut budget = crate::MemoryBudget::unbounded();
        let mut scope = budget.scope();
        let mut sink = scope.sink("datetime comparison");
        let n = counts.len();
        let mut out = sink.vec::<bool>(n)?;
        match op {
            Eq if on_floor => {
                for raw in counts { out.try_push(raw == floor, &mut sink)?; }
            }
            Eq => {
                for _ in 0..n { out.try_push(false, &mut sink)?; }
            }
            Ne if on_floor => {
                for _ in 0..n { out.try_push(true, &mut sink)?; }
            }
            Ne => {
                for raw in counts { out.try_push(raw != floor, &mut sink)?; }
            }
            Lt | Le if on_floor => {
                for raw in counts { out.try_push(raw >= floor, &mut sink)?; }
            }
            Lt | Le => {
                for raw in counts { out.try_push(raw > floor, &mut sink)?; }
            }
            Gt | Ge if on_floor => {
                for raw in counts { out.try_push(raw != NAT && raw <= floor, &mut sink)?; }
            }
            Gt | Ge => {
                for raw in counts { out.try_push(raw != NAT && raw < floor, &mut sink)?; }
            }
        }
        drop(sink);
        scope.commit();
        Ok(out.into_parts().0)
    }
}

/// Nanosecond duration of a frequency unit (`D`/`d`, `h`/`H`, `min`/`T`/`m`, `s`/`S`, `ms`, `us`, `ns`).
pub(super) fn freq_unit_ns(unit: &str) -> Option<i64> {
    let canonical = match unit {
        "d" => "D",
        "H" => "h",
        "min" | "T" => "m",
        "S" => "s",
        "D" | "h" | "m" | "s" | "ms" | "us" | "ns" => unit,
        _ => return None,
    };
    let TimeUnit::Fixed(atto) = TimeUnit::parse(canonical)? else {
        return None;
    };
    i64::try_from(atto / AS_PER_NS).ok()
}

/// A NumPy `timedelta64[count unit]` value as a nanosecond duration. Its `NaT`
/// and the calendar units (a month or year has no fixed length) raise; a duration
/// past the i64 range raises.
pub fn timedelta64_to_ns(value: i64, unit: &str, count: i64) -> Result<i64> {
    if value == NAT {
        return Err(VolasError::Value(
            "NaT is not a valid timedelta; a missing duration has no arithmetic".into(),
        ));
    }
    let (src_unit, src_step) = parse_unit_and_step(unit, count)?;
    if src_unit.is_calendar() {
        return Err(VolasError::Value(format!(
            "a timedelta64[{unit}] has no fixed length in nanoseconds"
        )));
    }
    rescale_exact(
        i128::from(value),
        src_unit,
        src_step,
        TimeUnit::NANOSECOND,
        1,
        true,
        || format!("{value} × {count}{unit} is not a whole number of nanoseconds"),
    )
    .map_err(|err| match err {
        VolasError::Overflow(_) => out_of_range(),
        other => other,
    })
}

/// Convert an epoch integer with a strongly typed [`TimeUnit`] to a UTC instant
/// in nanoseconds. Returns `VolasError::Overflow` if the result is outside the
/// `datetime64[ns]` range (or on the `NaT` sentinel).
pub fn epoch_value_to_ns(value: i64, unit: TimeUnit) -> Result<i64> {
    if let Some(scale) = unit.ns_per_unit() {
        return scale_integer_epoch(value, scale)
            .map_err(|_| epoch_out_of_range(value, unit.epoch_unit_str().unwrap_or("unit")));
    }
    rescale_exact(
        i128::from(value),
        unit,
        1,
        TimeUnit::NANOSECOND,
        1,
        false,
        || format!("epoch {value} is not a whole number of nanoseconds"),
    )
    .map_err(|err| match err {
        VolasError::Overflow(_) => out_of_range(),
        other => other,
    })
}

fn scale_integer_epoch(value: i64, scale: i128) -> Result<i64> {
    instant_wide(i128::from(value).checked_mul(scale).ok_or_else(out_of_range)?)
}

fn epoch_out_of_range(value: impl std::fmt::Display, unit: &str) -> VolasError {
    super::text_range_error(format_args!("epoch {value} {unit}"))
}

/// Scale a **floating-point** epoch `value` to nanoseconds — the ONE float-epoch
/// rule: the float's exact binary value × the unit, rounded to the nearest
/// nanosecond, ties to even. No intermediate product is rounded first, so an
/// exactly representable fraction (`1577836800.25 s`) is exact and a long epoch
/// keeps every nanosecond its float holds (`1704067200.000001 s` → `…954`, as
/// pandas). `NaN` is an `InvalidCastValue`
/// error; `±inf` or an out-of-range result is an `Overflow` error.
pub fn epoch_float_to_ns(value: f64, unit: EpochUnit) -> Result<i64> {
    let scale = unit.scale();
    let unit = unit.as_str();
    if value.is_infinite() {
        return Err(epoch_out_of_range(value, unit));
    }
    if value.is_nan() {
        return Err(VolasError::InvalidCastValue(format!("{value} is not a finite epoch")));
    }
    // value = ±m · 2^e exactly (IEEE-754 binary64)
    let (significand, e) = finite_parts(value);
    let product = i128::from(significand) * scale; // < 2^83
    let magnitude = match e {
        // a normal float this large is ≥ 2^93 ns, far past the range
        e if e > 40 => None,
        e if e >= 0 => Some(product << e),
        e => Some(shr_half_even(product, -e)),
    };
    magnitude
        .map(|v| if value.is_sign_negative() { -v } else { v })
        .ok_or_else(out_of_range)
        .and_then(instant_wide)
        .map_err(|_| epoch_out_of_range(value, unit))
}

/// Read an epoch written as decimal TEXT (`"1704067200.123456789"`, `"-1.5"`,
/// `"1.7e9"`) in `unit` — exactly, never through a float: the decimal value × the
/// unit must fall on the nanosecond grid (trailing zeros past nanoseconds are exact;
/// nonzero sub-nanosecond digits raise `PrecisionLoss`). Text that is not a finite
/// decimal number (`inf`, `nan`, a date) is a `Value` error; an instant outside the
/// range an `Overflow` error.
pub fn epoch_text_to_ns(text: &str, unit: EpochUnit) -> Result<i64> {
    let scale = unit.scale();
    let unit = unit.as_str();
    let t = text.trim();
    let bad = || {
        let (preview, suffix) = text_preview(t);
        VolasError::Value(format!("could not parse epoch {preview:?}{suffix} (a decimal number)"))
    };
    let range = || {
        let (preview, suffix) = text_preview(t);
        epoch_out_of_range(format_args!("{preview}{suffix}"), unit)
    };
    let (neg, body) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let (mantissa, exp_res) = match body.split_once(['e', 'E']) {
        Some((m, e)) => {
            // Integer parsing can report overflow before reaching a malformed tail.
            if !signed_ascii_integer(e) {
                return Err(bad());
            }
            (m, e.parse::<i64>())
        }
        None => (body, Ok(0)),
    };
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if int.is_empty() && frac.is_empty() {
        return Err(bad());
    }
    // Keep enough leading digits to detect range overflow and enough trailing
    // information to check exact precision even when the magnitude is too large.
    const KEPT_DIGITS: usize = 36;
    let mut d = 0i128;
    let mut significant = 0;
    let mut trailing_zeros = 0;
    for byte in int.bytes().chain(frac.bytes()) {
        if !byte.is_ascii_digit() {
            return Err(bad());
        }
        let digit = byte - b'0';
        if significant == 0 && digit == 0 {
            continue;
        }
        significant += 1;
        trailing_zeros = if digit == 0 { trailing_zeros + 1 } else { 0 };
        if significant <= KEPT_DIGITS {
            d = d * 10 + i128::from(digit);
        }
    }
    let exp = match exp_res {
        Ok(e) => e,
        Err(err) => match err.kind() {
            std::num::IntErrorKind::PosOverflow => {
                if d == 0 {
                    return Ok(0);
                }
                return Err(range());
            }
            std::num::IntErrorKind::NegOverflow => {
                if d == 0 {
                    return Ok(0);
                }
                return Err(super::sub_nanosecond_precision_loss());
            }
            _ => return Err(bad()),
        },
    };
    let scale_power = i128::from(exp) + i128::from(scale.ilog10()) - frac.len() as i128;
    super::require_whole_nanoseconds(d != 0 && scale_power + (trailing_zeros as i128) < 0)?;
    let pow = scale_power + significant.saturating_sub(KEPT_DIGITS) as i128;
    let magnitude = if d == 0 {
        Some(0)
    } else if pow >= 0 {
        u32::try_from(pow).ok().and_then(|p| 10i128.checked_pow(p)).and_then(|f| d.checked_mul(f))
    } else {
        // At least one nonzero digit remains. The divisibility check bounds
        // the divisor by the number of retained digits.
        Some(d / 10i128.pow((-pow) as u32))
    };
    magnitude
        .map(|v| if neg { -v } else { v })
        .ok_or_else(out_of_range)
        .and_then(instant_wide)
        .map_err(|_| range())
}

/// `p / 2^k` rounded half to even, for `0 ≤ p < 2^83`.
fn shr_half_even(p: i128, k: i32) -> i128 {
    if k > 84 {
        return 0; // below half a nanosecond
    }
    let q = p >> k;
    let rem = p - (q << k);
    let half = 1i128 << (k - 1);
    if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
}

pub(crate) fn signed_ascii_integer(text: &str) -> bool {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}
