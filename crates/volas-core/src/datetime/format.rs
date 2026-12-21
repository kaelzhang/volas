//! The supported strftime vocabulary, shared by formatting and explicit parsing.

use std::fmt::Write;

use super::{Civil, NAT};
use crate::{
    coords::InstantNs,
    error::{Result, VolasError},
    materialization::{AdmittedString, AdmittedVec, AllocSink, MemoryBudget},
    tz::Tz,
};

pub(super) const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
pub(super) const WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Spec {
    pub code: char,
    pub pad: Option<char>,
    pub digits: usize,
    pub dot: bool,
    pub colons: usize,
    pub alternate: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Token<'a> {
    Literal(&'a str),
    Space(&'a str),
    Field(Spec),
}

pub(super) fn tokens_in<'a>(
    fmt: &'a str,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Option<AdmittedVec<Token<'a>>>> {
    let mut count = 0;
    if tokenize(fmt, &mut |_| count += 1).is_none() {
        return Ok(None);
    }
    let mut tokens = sink.vec::<Token<'a>>(count)?;
    let mut alloc_err = None;
    tokenize(fmt, &mut |token| {
        if alloc_err.is_none() {
            if let Err(err) = tokens.try_push(token, sink) {
                alloc_err = Some(err);
            }
        }
    })
    .expect("validated datetime format");
    if let Some(err) = alloc_err {
        return Err(err);
    }
    Ok(Some(tokens))
}

pub(super) fn tokenize<'a>(fmt: &'a str, emit: &mut impl FnMut(Token<'a>)) -> Option<()> {
    let mut at = 0;
    while at < fmt.len() {
        let ch = fmt[at..].chars().next()?;
        if ch != '%' {
            let start = at;
            let space = ch.is_whitespace();
            while at < fmt.len() {
                let ch = fmt[at..].chars().next()?;
                if ch == '%' || ch.is_whitespace() != space {
                    break;
                }
                at += ch.len_utf8();
            }
            emit(if space {
                Token::Space(&fmt[start..at])
            } else {
                Token::Literal(&fmt[start..at])
            });
            continue;
        }
        at += 1;
        let mut next = || {
            let ch = fmt.get(at..)?.chars().next()?;
            at += ch.len_utf8();
            Some(ch)
        };
        let mut code = next()?;
        let mut spec = Spec {
            code,
            pad: None,
            digits: 0,
            dot: false,
            colons: 0,
            alternate: false,
        };
        if matches!(code, '-' | '_' | '0') {
            spec.pad = Some(code);
            code = next()?;
        } else if code == '#' {
            spec.alternate = true;
            code = next()?;
        }
        while code == ':' {
            spec.colons += 1;
            code = next()?;
        }
        if code == '.' {
            spec.dot = true;
            code = next()?;
        }
        if matches!(code, '3' | '6' | '9') {
            spec.digits = code.to_digit(10)? as usize;
            code = next()?;
        }
        spec.code = code;
        if (spec.colons > 0 && (code != 'z' || spec.colons > 3))
            || (spec.alternate && code != 'z')
            || ((spec.dot || spec.digits > 0) && code != 'f')
            || (spec.pad.is_some()
                && (!"CYGgydemHkIlMSfjUuVWwqs".contains(code) || spec.dot || spec.digits > 0))
        {
            return None;
        }
        let expanded = match code {
            'D' | 'x' => Some("%m/%d/%y"),
            'F' => Some("%Y-%m-%d"),
            'v' => Some("%e-%b-%Y"),
            'R' => Some("%H:%M"),
            'T' | 'X' => Some("%H:%M:%S"),
            'r' => Some("%I:%M:%S %p"),
            'c' => Some("%a %b %e %H:%M:%S %Y"),
            _ => None,
        };
        if let Some(fmt) = expanded {
            tokenize(fmt, emit)?;
        } else {
            emit(match code {
                '%' => Token::Literal("%"),
                't' => Token::Space("\t"),
                'n' => Token::Space("\n"),
                _ if "AaBbChCYGgydemHkIlMSfjUuVWwqspPzZ+".contains(code) => Token::Field(spec),
                _ => return None,
            });
        }
    }
    Some(())
}

/// The numeric field and its default width/padding.
pub(super) fn number(c: Civil, code: char, seconds: i64) -> Option<(i64, usize, char)> {
    let (n, width) = match code {
        'Y' => (c.year(), 4),
        'G' => (c.iso_calendar().0, 4),
        'C' => (c.year().div_euclid(100), 2),
        'y' => (c.year().rem_euclid(100), 2),
        'g' => (c.iso_calendar().0.rem_euclid(100), 2),
        'm' => (c.month(), 2),
        'd' | 'e' => (c.day(), 2),
        'H' | 'k' => (c.hour(), 2),
        'I' | 'l' => ((c.hour() + 11) % 12 + 1, 2),
        'M' => (c.minute(), 2),
        'S' => (c.second(), 2),
        'j' => (c.day_of_year(), 3),
        'q' => (c.quarter(), 1),
        'w' => ((c.weekday() + 1) % 7, 1),
        'u' => (c.weekday() + 1, 1),
        'V' => (c.iso_calendar().1, 2),
        'U' => ((c.day_of_year() + 6 - (c.weekday() + 1) % 7) / 7, 2),
        'W' => ((c.day_of_year() + 6 - c.weekday()) / 7, 2),
        's' => (seconds, 0),
        _ => return None,
    };
    Some((
        n,
        width,
        if matches!(code, 'e' | 'k' | 'l') {
            ' '
        } else {
            '0'
        },
    ))
}

const UNPADDED_CODES: [char; 12] = ['y', 'g', 'm', 'd', 'H', 'I', 'M', 'S', 'j', 'V', 'U', 'W'];
const VAR_SLOTS: usize = 23;

/// Compact compile-time summary of token byte widths (stack-only, no extra heap
/// allocation): `fixed_bytes` sums constant-width tokens while `counts` tallies
/// each variable-width directive so [`Strftime::output_bytes`] is exact in O(1).
struct OutputWidth {
    fixed_bytes: u128,
    var_mask: u32,
    counts: [usize; VAR_SLOTS],
    has_alternate: bool,
}

impl OutputWidth {
    fn from_tokens(tokens: &[Token<'_>]) -> Self {
        let mut width = Self {
            fixed_bytes: 0,
            var_mask: 0,
            counts: [0; VAR_SLOTS],
            has_alternate: false,
        };
        for token in tokens {
            match *token {
                Token::Literal(s) | Token::Space(s) => {
                    let n = s.len() as u128;
                    width.fixed_bytes = width.fixed_bytes.saturating_add(n);
                }
                Token::Field(spec) => {
                    if spec.alternate {
                        width.has_alternate = true;
                        continue;
                    }
                    if let Some(slot) = var_slot(spec) {
                        width.var_mask |= 1u32 << slot;
                        width.counts[slot] = width.counts[slot].saturating_add(1);
                    } else {
                        let n = fixed_field_bytes(spec) as u128;
                        width.fixed_bytes = width.fixed_bytes.saturating_add(n);
                    }
                }
            }
        }
        width
    }
}

fn var_slot(spec: Spec) -> Option<usize> {
    Some(match spec.code {
        '+' => 0,
        'A' => 1,
        'B' => 2,
        'f' if spec.dot && spec.digits == 0 => 3,
        'f' if spec.pad == Some('-') => 4,
        'z' => 5 + spec.colons,
        'Z' => 9,
        's' => 10,
        c if spec.pad == Some('-') => {
            let norm = match c {
                'e' => 'd',
                'k' => 'H',
                'l' => 'I',
                other => other,
            };
            let pos = UNPADDED_CODES.iter().position(|&k| k == norm)?;
            11 + pos
        }
        _ => return None,
    })
}

fn fixed_field_bytes(spec: Spec) -> usize {
    match spec.code {
        'a' | 'b' | 'h' | 'j' => 3,
        'p' | 'P' | 'C' => 2,
        'Y' | 'G' => 4,
        'f' => {
            if spec.pad.is_some() {
                9
            } else {
                usize::from(spec.dot) + if spec.digits == 0 { 6 } else { spec.digits }
            }
        }
        'q' | 'w' | 'u' => 1,
        _ => 2,
    }
}

/// Format one instant's civil fields with Python's six-digit `%f` and its real
/// UTC `%s`; all zone fields come from the value's retained rules.
pub struct Strftime<'a> {
    fmt: &'a str,
    tokens: AdmittedVec<Token<'a>>,
    width: OutputWidth,
}

impl<'a> Strftime<'a> {
    /// Exact byte layout of the token storage required by [`Self::new_in`],
    /// without allocating. Returns `Err(VolasError::Value(..))` on invalid format.
    #[doc(hidden)]
    pub fn token_layout(fmt: &str) -> Result<crate::materialization::VecLayout<u8>> {
        let mut count = 0usize;
        let mut has_alternate = false;
        let ok = tokenize(fmt, &mut |token| {
            count += 1;
            if let Token::Field(spec) = token {
                if spec.alternate {
                    has_alternate = true;
                }
            }
        });
        if ok.is_none() || has_alternate {
            return Err(VolasError::Value(format!("invalid strftime format {fmt:?}")));
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<Token<'static>>())
            .ok_or_else(|| crate::materialization::capacity_overflow("strftime format tokens"))?;
        Ok(crate::materialization::VecLayout::new(bytes))
    }

    /// Parse and validate `fmt` at construction time, funding tokens from `sink`.
    /// Invalid format strings immediately return `Err(VolasError::Value(..))` even
    /// if only `NAT` is formatted later.
    pub fn new_in(fmt: &'a str, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        let mut token_sink = sink.with_role("strftime format tokens");
        let Some(tokens) = tokens_in(fmt, &mut token_sink)? else {
            drop(token_sink);
            return Err(VolasError::Value(format!("invalid strftime format {fmt:?}")));
        };
        drop(token_sink);
        let width = OutputWidth::from_tokens(tokens.as_slice());
        if width.has_alternate {
            return Err(VolasError::Value(format!("invalid strftime format {fmt:?}")));
        }
        Ok(Self { fmt, tokens, width })
    }

    /// Parse and validate `fmt` at construction time against `budget`.
    pub fn new_in_budget(fmt: &'a str, budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let mut sink = scope.sink("strftime format tokens");
        let out = Self::new_in(fmt, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    /// Whether every non-NaT instant in any valid zone produces the same byte length.
    #[inline]
    pub fn is_fixed_width(&self) -> bool {
        !self.width.has_alternate && self.width.var_mask == 0
    }

    /// Exact UTF-8 byte length emitted for `(ns, tz)`, validating the offset before any allocation.
    pub fn output_bytes(&self, ns: i64, tz: &Tz) -> Result<u128> {
        output_bytes_for(self.fmt, &self.width, ns, tz)
    }

    /// Format one value with the shared compiled vocabulary.
    pub fn format(&self, ns: i64, tz: &Tz) -> Result<String> {
        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let mut sink = scope.sink("strftime bytes");
        let out = self.format_in(ns, tz, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    pub(super) fn format_in(&self, ns: i64, tz: &Tz, sink: &mut AllocSink<'_, '_>) -> Result<String> {
        let mut out = sink.string(0)?;
        self.format_into(InstantNs(ns), tz, &mut out, sink)?;
        Ok(out.into_parts().0)
    }

    /// Format one value into an admitted scratch string (cleared first), reserving its
    /// exact byte length against `sink`.
    pub fn format_into(
        &self,
        ns: InstantNs,
        tz: &Tz,
        out: &mut AdmittedString,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        out.clear();
        let exact = self.output_bytes(ns.0, tz)?;
        let need = usize::try_from(exact)
            .map_err(|_| crate::materialization::capacity_overflow("strftime bytes"))?;
        let mut str_sink = sink.with_role("strftime bytes");
        out.try_reserve_exact(need, &mut str_sink)?;
        let mut writer = AdmittedWriter { out, sink: &mut str_sink, err: None };
        self.write_prepared_to(ns.0, tz, &mut writer);
        if let Some(err) = writer.err {
            return Err(err);
        }
        drop(str_sink);
        debug_assert_eq!(out.len() as u128, exact);
        Ok(())
    }

    pub(crate) fn write_prepared_to(&self, ns: i64, tz: &Tz, out: &mut impl Write) {
        write_tokens_to(self.tokens.as_slice(), ns, tz, out);
    }

    /// Compile and validate `fmt` funded on an AR7 [`crate::budget::MemoryReservation`].
    #[doc(hidden)]
    pub fn new_funded(
        fmt: &'a str,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<StrftimeFunded<'a>> {
        let mut count = 0usize;
        let mut has_alternate = false;
        let ok = tokenize(fmt, &mut |token| {
            count += 1;
            if let Token::Field(spec) = token {
                if spec.alternate {
                    has_alternate = true;
                }
            }
        });
        if ok.is_none() || has_alternate {
            return Err(VolasError::Value(format!("invalid strftime format {fmt:?}")));
        }
        let mut tokens =
            crate::budget::try_alloc_exact_vec::<Token<'a>>(count, res, "strftime format tokens")?;
        tokenize(fmt, &mut |token| tokens.push(token)).expect("validated datetime format");
        let bytes = (tokens.capacity() as u128)
            .saturating_mul(std::mem::size_of::<Token<'a>>() as u128);
        let carved = res.carve_retained(
            bytes.min(u64::MAX as u128) as u64,
            "strftime format tokens",
        )?;
        let width = OutputWidth::from_tokens(&tokens);
        Ok(StrftimeFunded {
            fmt,
            tokens,
            _hold: carved.into_hold_infallible(),
            width,
        })
    }
}

/// AR7 reservation-funded compiled `strftime` formatter.
pub struct StrftimeFunded<'a> {
    fmt: &'a str,
    // Field order is load-bearing (AR7 §5.2): `tokens` drops strictly before `_hold`.
    tokens: Vec<Token<'a>>,
    _hold: crate::budget::MemoryHold,
    width: OutputWidth,
}

impl<'a> StrftimeFunded<'a> {
    #[doc(hidden)]
    #[inline]
    pub fn is_fixed_width(&self) -> bool {
        !self.width.has_alternate && self.width.var_mask == 0
    }

    #[doc(hidden)]
    pub fn output_bytes(&self, ns: i64, tz: &Tz) -> Result<u128> {
        output_bytes_for(self.fmt, &self.width, ns, tz)
    }

    pub(crate) fn write_prepared_to(&self, ns: i64, tz: &Tz, out: &mut impl Write) {
        write_tokens_to(&self.tokens, ns, tz, out);
    }

    /// Format one instant into `out` (cleared first), reserving its exact byte length on `res`.
    #[doc(hidden)]
    pub fn format_into_funded(
        &self,
        ns: i64,
        tz: &Tz,
        out: &mut String,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<()> {
        out.clear();
        let exact = self.output_bytes(ns, tz)?;
        let need = usize::try_from(exact)
            .map_err(|_| crate::materialization::capacity_overflow("strftime bytes"))?;
        crate::budget::try_grow_exact_string(out, need, res, "strftime bytes")?;
        self.write_prepared_to(ns, tz, out);
        debug_assert_eq!(out.len() as u128, exact);
        Ok(())
    }
}

fn output_bytes_for(fmt: &str, width: &OutputWidth, ns: i64, tz: &Tz) -> Result<u128> {
    if ns == NAT {
        return Ok(3);
    }
    let invalid = || VolasError::Value(format!("invalid strftime format {fmt:?}"));
    let off = tz.offset_secs_at(ns);
    if off.unsigned_abs() > crate::tz::MAX_ABS_OFFSET_SECS as u32 {
        return Err(invalid());
    }
    let mut total = width.fixed_bytes;
    let mut mask = width.var_mask;
    if mask == 0 {
        return Ok(total);
    }
    let mut cached_wall: Option<Civil> = None;
    let mut wall = || *cached_wall.get_or_insert_with(|| tz.wall(ns));
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let each: usize = match idx {
            0 => 19 + fraction_len(ns.rem_euclid(1_000_000_000) as u32) + offset_len(off, 1),
            1 => WEEKDAYS[wall().weekday() as usize].len(),
            2 => MONTHS[wall().month() as usize - 1].len(),
            3 => fraction_len(ns.rem_euclid(1_000_000_000) as u32),
            4 => signed_digits_len(ns.rem_euclid(1_000_000_000)),
            5..=8 => if tz.is_aware() { offset_len(off, idx - 5) } else { 0 },
            9 => tz.zone_name_len_at(ns),
            10 => signed_digits_len(ns.div_euclid(1_000_000_000)),
            _ => {
                let (n, _, _) = number(wall(), UNPADDED_CODES[idx - 11], 0).unwrap();
                signed_digits_len(n)
            }
        };
        total = total.saturating_add((width.counts[idx] as u128).saturating_mul(each as u128));
    }
    Ok(total)
}

fn write_tokens_to(tokens: &[Token<'_>], ns: i64, tz: &Tz, out: &mut impl Write) {
    if ns == NAT {
        let _ = out.write_str("NaT");
        return;
    }
    let off = tz.offset_secs_at(ns);
    let wall = tz.wall(ns);
    for token in tokens {
        match token {
            Token::Literal(s) | Token::Space(s) => { let _ = out.write_str(s); }
            Token::Field(spec) => {
                if let Some((n, width, default_pad)) =
                    number(wall, spec.code, ns.div_euclid(1_000_000_000)).or_else(|| {
                        (spec.code == 'f' && spec.pad.is_some()).then_some((
                            wall.nanosecond() as i64,
                            9,
                            '0',
                        ))
                    })
                {
                    let pad = match spec.pad {
                        Some('-') => None,
                        Some('_') => Some(' '),
                        Some('0') => Some('0'),
                        _ => Some(default_pad),
                    };
                    push_number(out, n, width, pad);
                    continue;
                }
                match spec.code {
                    '+' => {
                        let _ = write!(out, "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
                            wall.year(), wall.month(), wall.day(), wall.hour(), wall.minute(), wall.second());
                        push_fraction(out, wall.nanosecond());
                        push_offset(out, off, 1);
                    }
                    'a' => { let _ = out.write_str(&WEEKDAYS[wall.weekday() as usize][..3]); }
                    'A' => { let _ = out.write_str(WEEKDAYS[wall.weekday() as usize]); }
                    'b' | 'h' => { let _ = out.write_str(&MONTHS[wall.month() as usize - 1][..3]); }
                    'B' => { let _ = out.write_str(MONTHS[wall.month() as usize - 1]); }
                    'p' => { let _ = out.write_str(if wall.hour() < 12 { "AM" } else { "PM" }); }
                    'P' => { let _ = out.write_str(if wall.hour() < 12 { "am" } else { "pm" }); }
                    'f' => {
                        let n = wall.nanosecond();
                        if spec.dot && spec.digits == 0 {
                            push_fraction(out, n);
                        } else {
                            if spec.dot {
                                let _ = out.write_char('.');
                            }
                            let width = if spec.digits == 0 { 6 } else { spec.digits };
                            push_number(out, (n / 10u32.pow((9 - width) as u32)) as i64, width, Some('0'));
                        }
                    }
                    'z' if tz.is_aware() => push_offset(out, off, spec.colons),
                    'Z' if tz.is_aware() => tz.write_zone_name(ns, out),
                    'z' | 'Z' => {}
                    _ => unreachable!("the tokenizer admits only supported fields"), // LCOV_EXCL_LINE
                }
            }
        }
    }
}

struct AdmittedWriter<'a, 's, 'b> {
    out: &'a mut AdmittedString,
    sink: &'a mut AllocSink<'s, 'b>,
    err: Option<VolasError>,
}

impl Write for AdmittedWriter<'_, '_, '_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        if self.err.is_some() {
            return Err(std::fmt::Error);
        }
        if let Err(err) = self.out.try_push_str(s, self.sink) {
            self.err = Some(err);
            return Err(std::fmt::Error);
        }
        Ok(())
    }
}

fn signed_digits_len(n: i64) -> usize {
    let mut v = n.unsigned_abs();
    let mut digits = 1usize;
    while v >= 10 {
        v /= 10;
        digits += 1;
    }
    digits + usize::from(n < 0)
}

fn fraction_len(n: u32) -> usize {
    if n == 0 {
        0
    } else if n.is_multiple_of(1_000_000) {
        4
    } else if n.is_multiple_of(1_000) {
        7
    } else {
        10
    }
}

fn offset_len(off: i32, colons: usize) -> usize {
    if colons == 3 {
        return 3;
    }
    let has_colon = usize::from(colons > 0);
    let mut len = 5 + has_colon;
    if colons == 2 || !off.unsigned_abs().is_multiple_of(60) {
        len += 2 + has_colon;
    }
    len
}

/// Decimal scratch includes the sign in its width, keeping the original padding
/// before a negative sign (unlike Rust's sign-aware numeric formatter).
fn push_number(out: &mut impl Write, n: i64, width: usize, pad: Option<char>) {
    let mut scratch = [0u8; 20];
    let mut at = scratch.len();
    let mut value = n.unsigned_abs();
    loop {
        at -= 1;
        scratch[at] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 { break; }
    }
    if n < 0 { at -= 1; scratch[at] = b'-'; }
    if let Some(pad) = pad {
        for _ in 0..width.saturating_sub(scratch.len() - at) {
            let _ = out.write_char(pad);
        }
    }
    let _ = out.write_str(std::str::from_utf8(&scratch[at..]).unwrap());
}

fn push_fraction(out: &mut impl Write, n: u32) {
    if n == 0 { return; }
    let width = if n.is_multiple_of(1_000_000) { 3 } else if n.is_multiple_of(1_000) { 6 } else { 9 };
    let _ = out.write_char('.');
    push_number(out, (n / 10u32.pow(9 - width)) as i64, width as usize, Some('0'));
}

fn push_offset(out: &mut impl Write, off: i32, colons: usize) {
    let a = off.unsigned_abs();
    let _ = out.write_char(if off < 0 { '-' } else { '+' });
    push_number(out, (a / 3_600) as i64, 2, Some('0'));
    if colons == 3 { return; }
    if colons > 0 { let _ = out.write_char(':'); }
    push_number(out, (a / 60 % 60) as i64, 2, Some('0'));
    if colons == 2 || !a.is_multiple_of(60) {
        if colons > 0 { let _ = out.write_char(':'); }
        push_number(out, (a % 60) as i64, 2, Some('0'));
    }
}

#[cfg(test)]
mod scratch_tests {
    use super::*;

    #[test]
    fn decimal_scratch_keeps_signed_width_and_extreme_integers() {
        for n in [i64::MIN, -10_000, -100, -1, 0, 1, 99, 10_000, i64::MAX] {
            for width in [0usize, 2, 4, 9] {
                for pad in [None, Some('0'), Some(' ')] {
                    let digits = n.to_string();
                    let mut want = String::new();
                    if let Some(pad) = pad { want.extend(std::iter::repeat_n(pad, width.saturating_sub(digits.len()))); }
                    want.push_str(&digits);
                    let mut got = String::new();
                    push_number(&mut got, n, width, pad);
                    assert_eq!(got, want);
                }
            }
        }
    }
}
