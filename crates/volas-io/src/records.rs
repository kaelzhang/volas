//! Streaming record decoding backed by AR7 quantized reservations.

use std::cell::Cell;
use std::io::{self, Read};
use std::path::Path;

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, try_grow_exact_string,
    try_grow_exact_vec, MemoryBudget, MemoryReservation, ReservationHashMap,
};
use volas_core::{Result, VolasError};

use crate::error::IoError;

const CHUNK: usize = 8 * 1024;

/// Maximum additional logical bytes that can be admitted on `res` without
/// exceeding the ledger cap (accounting for quantization and existing headroom).
fn max_admittable_delta(res: &MemoryReservation) -> u64 {
    let headroom = res.held_bytes().saturating_sub(res.logical_bytes());
    let Some(budget) = res.budget() else {
        return headroom;
    };
    let report = budget.report();
    let limit = report.limit_bytes.min(u128::from(u64::MAX)) as u64;
    let avail = limit.saturating_sub(report.reserved_bytes);
    let max_held = res.held_bytes().saturating_add(avail).min(limit);
    let max_logical = if max_held >= limit {
        limit
    } else {
        let q = report.quantum_bytes.max(1);
        (max_held / q).saturating_mul(q)
    };
    max_logical
        .saturating_sub(res.logical_bytes())
        .max(headroom)
}

fn bounded_growth_cap<T>(
    current_cap: usize,
    needed: usize,
    min_cap: usize,
    res: &MemoryReservation,
) -> usize {
    let elem = std::mem::size_of::<T>();
    if elem == 0 {
        return needed;
    }
    let doubled = needed.max(current_cap.saturating_mul(2)).max(min_cap);
    let doubled_bytes = (doubled as u128).saturating_mul(elem as u128);
    let headroom = u128::from(res.held_bytes().saturating_sub(res.logical_bytes()));
    if doubled_bytes <= headroom {
        return doubled;
    }
    let max_add = max_admittable_delta(res) as usize;
    let max_cap = max_add / elem;
    if doubled > max_cap {
        max_cap.max(needed)
    } else {
        doubled
    }
}

/// Push `value` onto `vec`, growing geometrically with exact-capacity accounting
/// and clamping 2× growth to the remaining budget cap when near a cap boundary.
pub(crate) fn try_push_vec_bounded<T>(
    vec: &mut Vec<T>,
    value: T,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    if vec.len() == vec.capacity() && std::mem::size_of::<T>() > 0 {
        let needed = vec
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(role))?;
        let next_cap = bounded_growth_cap::<T>(vec.capacity(), needed, 4, res);
        try_grow_exact_vec(vec, next_cap, res, role)?;
    }
    vec.push(value);
    Ok(())
}

/// Extend `vec` from `slice`, growing with exact-capacity accounting and clamping
/// 2× growth to the remaining budget cap when near a cap boundary.
pub(crate) fn try_extend_vec_bounded<T: Copy>(
    vec: &mut Vec<T>,
    slice: &[T],
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    let needed = vec
        .len()
        .checked_add(slice.len())
        .ok_or_else(|| capacity_overflow(role))?;
    if needed > vec.capacity() && std::mem::size_of::<T>() > 0 {
        let next_cap = bounded_growth_cap::<T>(vec.capacity(), needed, 0, res);
        try_grow_exact_vec(vec, next_cap, res, role)?;
    }
    vec.extend_from_slice(slice);
    Ok(())
}

/// Append `text` onto `s`, growing with exact-capacity accounting and clamping
/// 2× growth to the remaining budget cap when near a cap boundary.
pub(crate) fn try_push_str_bounded(
    s: &mut String,
    text: &str,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    let needed = s
        .len()
        .checked_add(text.len())
        .ok_or_else(|| capacity_overflow(role))?;
    if needed > s.capacity() {
        let next_cap = bounded_growth_cap::<u8>(s.capacity(), needed, 0, res);
        try_grow_exact_string(s, next_cap, res, role)?;
    }
    s.push_str(text);
    Ok(())
}

/// The tokenizer's input is bounded independently of the length of a record.
/// The unescaped row and its field ends are reused until decoding is complete.
pub(super) struct Records<'a, R> {
    reader: R,
    path: Option<&'a Path>,
    delimiter: u8,
    input: Vec<u8>,
    start: usize,
    end: usize,
    eof: bool,
    ordinal: u64,
    line: u64,
    after_cr: bool,
    output: Vec<u8>,
    output_len: usize,
    ends: Vec<usize>,
    fields: usize,
}

impl<'a, R: Read> Records<'a, R> {
    pub(super) fn new(
        reader: R,
        path: Option<&'a Path>,
        delimiter: u8,
        res: &mut MemoryReservation,
    ) -> std::result::Result<Self, IoError> {
        let mut input = try_alloc_exact_vec::<u8>(CHUNK, res, "CSV record storage")?;
        input.resize(CHUNK, 0);
        let output = try_alloc_exact_vec::<u8>(128, res, "CSV record storage")?;
        let ends = try_alloc_exact_vec::<usize>(16, res, "CSV record storage")?;
        let mut records = Self {
            reader,
            path,
            delimiter,
            input,
            start: 0,
            end: 0,
            eof: false,
            ordinal: 0,
            line: 1,
            after_cr: false,
            output,
            output_len: 0,
            ends,
            fields: 0,
        };
        // Buffer the complete BOM candidate even when the stream yields one
        // byte at a time. Only the stream prefix can be a BOM.
        const BOM: &[u8] = b"\xef\xbb\xbf";
        records.refill(BOM.len())?;
        if records.input[..records.end].starts_with(BOM) {
            records.start = BOM.len();
        }
        Ok(records)
    }

    /// Free all record-decoding buffers strictly before shrinking their bytes on `res`.
    pub(super) fn release(self, res: &mut MemoryReservation) {
        let freed = (self.input.capacity() as u64)
            .saturating_add(self.output.capacity() as u64)
            .saturating_add(
                (self.ends.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<usize>() as u64),
            );
        drop(self);
        res.shrink(freed);
    }

    fn refill(&mut self, minimum: usize) -> std::result::Result<(), IoError> {
        self.start = 0;
        self.end = 0;
        while !self.eof && self.end < minimum {
            match self.reader.read(&mut self.input[self.end..]) {
                Ok(0) => self.eof = true,
                Ok(n) if n <= self.input.len() - self.end => self.end += n,
                Ok(_) => {
                    return Err(IoError::io(
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "CSV reader returned more bytes than requested",
                        ),
                        self.path.map(Path::to_path_buf),
                    ));
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(IoError::io(error, self.path.map(Path::to_path_buf))),
            }
        }
        Ok(())
    }

    fn read_byte(&mut self) -> std::result::Result<Option<u8>, IoError> {
        if self.start == self.end {
            if self.eof {
                return Ok(None);
            }
            self.refill(1)?;
            if self.end == 0 {
                return Ok(None);
            }
        }
        let byte = self.input[self.start];
        self.start += 1;
        self.line += u64::from(byte == b'\r' || (byte == b'\n' && !self.after_cr));
        self.after_cr = byte == b'\r';
        Ok(Some(byte))
    }

    pub(super) fn next(
        &mut self,
        context: &'static str,
        res: &mut MemoryReservation,
    ) -> std::result::Result<Option<Record<'_>>, IoError> {
        use FieldState::{AfterQuote, Quoted, Start, Unquoted};

        // Blank physical lines (including a split CRLF) carry no fields.
        let first = loop {
            match self.read_byte()? {
                Some(b'\r' | b'\n') => {}
                Some(byte) => break byte,
                None => return Ok(None),
            }
        };
        self.output_len = 0;
        self.fields = 0;
        self.ordinal += 1;
        let location = Location {
            ordinal: self.ordinal,
            line: self.line,
        };
        let mut state = Start;
        let mut byte = Some(first);
        loop {
            match (state, byte) {
                (Quoted, None) => {
                    return Err(
                        location
                            .error(context, format_args!("unterminated quoted field"))
                            .into(),
                    );
                }
                (Quoted, Some(b'"')) => state = AfterQuote,
                (Quoted, Some(value)) => {
                    write_token(
                        &mut self.output,
                        &mut self.output_len,
                        value,
                        res,
                        "CSV record bytes",
                    )?;
                }
                (AfterQuote, Some(b'"')) => {
                    write_token(
                        &mut self.output,
                        &mut self.output_len,
                        b'"',
                        res,
                        "CSV record bytes",
                    )?;
                    state = Quoted;
                }
                (_, None | Some(b'\r' | b'\n')) => {
                    write_token(
                        &mut self.ends,
                        &mut self.fields,
                        self.output_len,
                        res,
                        "CSV field ends",
                    )?;
                    break;
                }
                (_, Some(value)) if value == self.delimiter => {
                    write_token(
                        &mut self.ends,
                        &mut self.fields,
                        self.output_len,
                        res,
                        "CSV field ends",
                    )?;
                    state = Start;
                }
                (AfterQuote, Some(_)) => {
                    return Err(location
                        .error(context, format_args!("unexpected byte after closing quote"))
                        .into());
                }
                (Start, Some(b'"')) => state = Quoted,
                (_, Some(value)) => {
                    write_token(
                        &mut self.output,
                        &mut self.output_len,
                        value,
                        res,
                        "CSV record bytes",
                    )?;
                    state = Unquoted;
                }
            }
            byte = self.read_byte()?;
        }

        let invalid = || location.error(context, format_args!("invalid UTF-8 in CSV field"));
        let text = std::str::from_utf8(&self.output[..self.output_len]).map_err(|_| invalid())?;
        let ends = &self.ends[..self.fields];
        if ends.iter().any(|&end| !text.is_char_boundary(end)) {
            return Err(invalid().into());
        }
        Ok(Some(Record {
            text,
            ends,
            location,
        }))
    }
}

#[derive(Clone, Copy)]
enum FieldState {
    Start,
    Unquoted,
    Quoted,
    AfterQuote,
}

fn write_token<T>(
    values: &mut Vec<T>,
    used: &mut usize,
    value: T,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    if let Some(slot) = values.get_mut(*used) {
        *slot = value;
    } else {
        try_push_vec_bounded(values, value, res, role)?;
    }
    *used += 1;
    Ok(())
}

#[derive(Clone, Copy)]
struct Location {
    ordinal: u64,
    line: u64,
}

impl Location {
    fn error(self, context: &str, detail: std::fmt::Arguments<'_>) -> VolasError {
        let Self { ordinal, line } = self;
        VolasError::Value(format!("{context}: record {ordinal} (line {line}): {detail}"))
    }
}

pub(super) struct Record<'a> {
    text: &'a str,
    ends: &'a [usize],
    location: Location,
}

impl<'a> Record<'a> {
    pub(super) fn len(&self) -> usize {
        self.ends.len()
    }

    pub(super) fn wrong_width(&self, expected: usize) -> VolasError {
        self.location.error(
            "bad CSV record",
            format_args!("found {} fields, expected {expected}", self.len()),
        )
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &'a str> + 'a {
        let text = self.text;
        let ends = self.ends;
        let mut start = 0;
        ends.iter().map(move |&end| {
            let cell = &text[start..end];
            start = end;
            cell
        })
    }
}

fn digits(n: usize) -> usize {
    n.checked_ilog10().map_or(1, |n| n as usize + 1)
}

fn push_usize_exact(out: &mut String, mut n: usize) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let text = std::str::from_utf8(&buf[pos..]).expect("ASCII digits");
    debug_assert!(out.len() + text.len() <= out.capacity());
    out.push_str(text);
}

pub(super) fn copy_string(
    value: &str,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<String> {
    let mut out = try_alloc_exact_string(value.len(), res, role)?;
    out.push_str(value);
    Ok(out)
}

pub(super) fn positional_names(count: usize, res: &mut MemoryReservation) -> Result<Vec<String>> {
    let mut names = try_alloc_exact_vec::<String>(count, res, "CSV header names")?;
    for i in 0..count {
        let mut name = try_alloc_exact_string(digits(i), res, "CSV header text")?;
        push_usize_exact(&mut name, i);
        names.push(name);
    }
    Ok(names)
}

fn deduplicate_header(
    name: &str,
    suffixes: &ReservationHashMap<&str, Cell<usize>>,
    res: &mut MemoryReservation,
) -> Result<Option<String>> {
    let Some(next) = suffixes.get(name) else {
        return Ok(None);
    };
    let mut suffix = next.get();
    if suffix == 0 {
        next.set(1);
        return Ok(None);
    }
    loop {
        let cap = name
            .len()
            .checked_add(1 + digits(suffix))
            .ok_or_else(|| capacity_overflow("CSV header text"))?;
        let mut candidate = try_alloc_exact_string(cap, res, "CSV header text")?;
        candidate.push_str(name);
        candidate.push('.');
        push_usize_exact(&mut candidate, suffix);
        suffix += 1;
        if suffixes.get(candidate.as_str()).is_none() {
            next.set(suffix);
            return Ok(Some(candidate));
        }
        let freed = candidate.capacity() as u64;
        drop(candidate);
        res.shrink(freed);
    }
}

/// Disambiguate repeats while leaving each explicit first occurrence in place.
pub(super) fn column_names(
    record: &Record<'_>,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> Result<(Vec<String>, Vec<bool>)> {
    let count = record.len();
    let mut names = try_alloc_exact_vec::<String>(count, res, "CSV header names")?;
    let mut blanks = try_alloc_exact_vec::<bool>(count, res, "CSV blank headers")?;
    let mut suffixes = ReservationHashMap::<&str, Cell<usize>>::try_with_capacity(
        count,
        budget,
        "CSV header lookup",
    )?;
    for name in record.iter().filter(|name| !name.is_empty()) {
        if suffixes.get(name).is_none() {
            suffixes.try_insert(name, Cell::new(0))?;
        }
    }
    for name in record.iter() {
        blanks.push(name.is_empty());
        let resolved = match deduplicate_header(name, &suffixes, res)? {
            Some(deduped) => deduped,
            None => copy_string(name, res, "CSV header text")?,
        };
        names.push(resolved);
    }
    // Assign placeholders only after explicit names, so "Unnamed: N" in the
    // source keeps its spelling and the placeholder takes a free suffix.
    for (i, name) in names
        .iter_mut()
        .enumerate()
        .filter(|(_, name)| name.is_empty())
    {
        let cap = "Unnamed: ".len() + digits(i);
        let mut placeholder = try_alloc_exact_string(cap, res, "CSV header text")?;
        placeholder.push_str("Unnamed: ");
        push_usize_exact(&mut placeholder, i);
        let replacement = match deduplicate_header(placeholder.as_str(), &suffixes, res)? {
            Some(deduped) => {
                let freed = placeholder.capacity() as u64;
                drop(placeholder);
                res.shrink(freed);
                deduped
            }
            None => placeholder,
        };
        debug_assert_eq!(name.capacity(), 0);
        *name = replacement;
    }
    Ok((names, blanks))
}
