//! Streaming record decoding and allocation accounting for CSV materialization.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::io::{self, Read};
use std::path::Path;

use volas_core::{hashtable_bytes, reserve_row_storage, MemoryBudget, Result, VolasError};

use crate::read::{ReadCsvOptions, DEFAULT_NA_VALUES};

const CHUNK: usize = 8 * 1024;

pub(super) fn map_bytes<K, V>(count: usize) -> u128 {
    hashtable_bytes(count, size_of::<(K, V)>())
}

pub(super) fn set_bytes<K>(count: usize) -> u128 {
    hashtable_bytes(count, size_of::<K>())
}

pub(super) fn vec_bytes<T>(values: &Vec<T>) -> u128 {
    values.capacity() as u128 * size_of::<T>() as u128
}

/// Tracks actual capacities separately from any bytes the caller has already
/// committed to the budget (for example, the Python argument conversions).
pub(super) struct Live {
    pub(super) budget: MemoryBudget,
    pub(super) bytes: u128,
}

impl Live {
    pub(super) fn check(&self, count: usize, extra: u128, role: &'static str) -> Result<()> {
        self.budget.check_transient(count, self.bytes + extra, role)
    }

    pub(super) fn retain(&mut self, count: usize, bytes: u128, role: &'static str) -> Result<()> {
        self.check(count, bytes, role)?;
        self.bytes += bytes;
        Ok(())
    }

    pub(super) fn reserve<T>(&mut self, values: &mut Vec<T>, target: usize, role: &'static str) -> Result<()> {
        if target > values.capacity() {
            // A moving reallocation needs both the old and new buffers.
            self.check(target, target as u128 * size_of::<T>() as u128, role)?;
            let old = vec_bytes(values);
            reserve_row_storage(target - values.len(), role, |n| values.try_reserve_exact(n))?;
            self.bytes += vec_bytes(values) - old;
        }
        Ok(())
    }

    pub(super) fn vec<T>(&mut self, capacity: usize, role: &'static str) -> Result<Vec<T>> {
        let mut values = Vec::new();
        self.reserve(&mut values, capacity, role)?;
        Ok(values)
    }

    pub(super) fn string(&mut self, capacity: usize, role: &'static str) -> Result<String> {
        self.check(capacity, capacity as u128, role)?;
        let mut text = String::new();
        reserve_row_storage(capacity, role, |n| text.try_reserve_exact(n))?;
        self.bytes += text.capacity() as u128;
        Ok(text)
    }

    pub(super) fn copy(&mut self, value: &str, role: &'static str) -> Result<String> {
        let mut text = self.string(value.len(), role)?;
        text.push_str(value);
        Ok(text)
    }

    pub(super) fn release(&mut self, bytes: u128) -> Result<()> {
        match self.bytes.checked_sub(bytes) {
            Some(remaining) => {
                self.bytes = remaining;
                Ok(())
            }
            None => Err(VolasError::Value(format!(
                "CSV live byte accounting underflow: {} < {bytes}",
                self.bytes
            ))),
        }
    }
}

/// The tokenizer's input is bounded independently of the length of a record.
/// The unescaped row and its field ends are reused until decoding is complete.
pub(super) struct Records<'a, R> {
    reader: R,
    path: &'a Path,
    delimiter: u8,
    input: Vec<u8>,
    start: usize,
    end: usize,
    eof: bool,
    ordinal: u64,
    line: u64,
    after_cr: bool,
    output: Vec<u8>,
    ends: Vec<usize>,
}

impl<'a, R: Read> Records<'a, R> {
    pub(super) fn new(reader: R, path: &'a Path, delimiter: u8, live: &mut Live) -> Result<Self> {
        let mut input = live.vec(CHUNK, "CSV input bytes")?;
        let output = live.vec(128, "CSV record bytes")?;
        let ends = live.vec(16, "CSV field ends")?;
        input.resize(CHUNK, 0);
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
            ends,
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

    fn refill(&mut self, minimum: usize) -> Result<()> {
        self.start = 0;
        self.end = 0;
        while !self.eof && self.end < minimum {
            match self.reader.read(&mut self.input[self.end..]) {
                Ok(0) => self.eof = true,
                Ok(n) => self.end += n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(VolasError::io(&error, self.path)),
            }
        }
        Ok(())
    }

    fn read_byte(&mut self) -> Result<Option<u8>> {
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
        live: &mut Live,
        context: &'static str,
    ) -> Result<Option<Record<'_>>> {
        use FieldState::{AfterQuote, Quoted, Start, Unquoted};

        // Blank physical lines (including a split CRLF) carry no fields.
        let first = loop {
            match self.read_byte()? {
                Some(b'\r' | b'\n') => {}
                Some(byte) => break byte,
                None => return Ok(None),
            }
        };
        self.output.clear();
        self.ends.clear();
        self.ordinal += 1;
        let location = Location { ordinal: self.ordinal, line: self.line };
        let mut state = Start;
        let mut byte = Some(first);
        loop {
            match (state, byte) {
                (Quoted, None) => {
                    return Err(location.error(context, format_args!("unterminated quoted field")));
                }
                (Quoted, Some(b'"')) => state = AfterQuote,
                (Quoted, Some(value)) => {
                    push_buffered(&mut self.output, value, live, "CSV record bytes")?;
                }
                (AfterQuote, Some(b'"')) => {
                    push_buffered(&mut self.output, b'"', live, "CSV record bytes")?;
                    state = Quoted;
                }
                (_, None | Some(b'\r' | b'\n')) => {
                    push_buffered(&mut self.ends, self.output.len(), live, "CSV field ends")?;
                    break;
                }
                (_, Some(value)) if value == self.delimiter => {
                    push_buffered(&mut self.ends, self.output.len(), live, "CSV field ends")?;
                    state = Start;
                }
                (AfterQuote, Some(_)) => {
                    return Err(location.error(
                        context,
                        format_args!("unexpected byte after closing quote"),
                    ));
                }
                (Start, Some(b'"')) => state = Quoted,
                (_, Some(value)) => {
                    push_buffered(&mut self.output, value, live, "CSV record bytes")?;
                    state = Unquoted;
                }
            }
            byte = self.read_byte()?;
        }

        let invalid = || location.error(context, format_args!("invalid UTF-8 in CSV field"));
        let text = std::str::from_utf8(&self.output).map_err(|_| invalid())?;
        if self.ends.iter().any(|&end| !text.is_char_boundary(end)) {
            return Err(invalid());
        }
        Ok(Some(Record { text, ends: &self.ends, location }))
    }

    pub(super) fn finish(self, live: &mut Live) -> Result<()> {
        live.release(vec_bytes(&self.input) + vec_bytes(&self.output) + vec_bytes(&self.ends))
    }
}

#[derive(Clone, Copy)]
enum FieldState {
    Start,
    Unquoted,
    Quoted,
    AfterQuote,
}

fn push_buffered<T>(
    values: &mut Vec<T>,
    value: T,
    live: &mut Live,
    role: &'static str,
) -> Result<()> {
    if values.len() == values.capacity() {
        let capacity = values.capacity().saturating_mul(2);
        live.reserve(values, capacity, role)?;
    }
    values.push(value);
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
        self.location.error("bad CSV record", format_args!("found {} fields, expected {expected}", self.len()))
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

pub(super) fn positional_names(count: usize, live: &mut Live) -> Result<Vec<String>> {
    let mut names = live.vec(count, "CSV header names")?;
    for i in 0..count {
        let mut name = live.string(digits(i), "CSV header text")?;
        write!(name, "{i}").expect("writing to a string");
        names.push(name);
    }
    Ok(names)
}

/// Disambiguate repeats while leaving each explicit first occurrence in place.
pub(super) fn column_names(record: &Record<'_>, live: &mut Live) -> Result<(Vec<String>, Vec<bool>)> {
    let count = record.len();
    let mut names = live.vec(count, "CSV header names")?;
    let mut blanks = live.vec(count, "CSV blank headers")?;
    live.check(count, map_bytes::<&str, Cell<usize>>(count), "CSV header lookup")?;
    let mut suffixes = HashMap::new();
    reserve_row_storage(count, "CSV header lookup", |n| suffixes.try_reserve(n))?;
    let table_bytes = map_bytes::<&str, Cell<usize>>(suffixes.capacity());
    live.bytes += table_bytes;
    for name in record.iter().filter(|name| !name.is_empty()) {
        suffixes.entry(name).or_insert(Cell::new(0));
    }
    let duplicate = |name: &str, live: &mut Live| -> Result<Option<String>> {
        let Some(next) = suffixes.get(name) else { return Ok(None) };
        let mut suffix = next.get();
        if suffix == 0 {
            next.set(1);
            return Ok(None);
        }
        loop {
            let mut candidate = live.string(name.len() + 1 + digits(suffix), "CSV header text")?;
            write!(candidate, "{name}.{suffix}").expect("writing to a string");
            suffix += 1;
            if !suffixes.contains_key(candidate.as_str()) {
                next.set(suffix);
                return Ok(Some(candidate));
            }
            live.release(candidate.capacity() as u128)?;
        }
    };
    for name in record.iter() {
        blanks.push(name.is_empty());
        names.push(match duplicate(name, live)? {
            Some(name) => name,
            None => live.copy(name, "CSV header text")?,
        });
    }
    // Assign placeholders only after explicit names, so "Unnamed: N" in the
    // source keeps its spelling and the placeholder takes a free suffix.
    for (i, name) in names.iter_mut().enumerate().filter(|(_, name)| name.is_empty()) {
        let mut placeholder = live.string("Unnamed: ".len() + digits(i), "CSV header text")?;
        write!(placeholder, "Unnamed: {i}").expect("writing to a string");
        *name = match duplicate(&placeholder, live)? {
            Some(name) => {
                live.release(placeholder.capacity() as u128)?;
                name
            }
            None => placeholder,
        };
    }
    live.release(table_bytes)?;
    Ok((names, blanks))
}

pub(super) fn na_tokens(opts: &ReadCsvOptions, live: &mut Live) -> Result<HashSet<String>> {
    let defaults = if opts.keep_default_na { DEFAULT_NA_VALUES } else { &[] };
    let mut tokens = HashSet::new();
    let mut bytes = 0;
    for token in defaults.iter().copied().chain(opts.na_values.iter().map(String::as_str)) {
        if tokens.contains(token) {
            continue;
        }
        if tokens.len() == tokens.capacity() {
            let count = tokens.len() + 1;
            live.check(count, set_bytes::<String>(count), "CSV missing-value lookup")?;
            reserve_row_storage(1, "CSV missing-value lookup", |n| tokens.try_reserve(n))?;
            let new_bytes = set_bytes::<String>(tokens.capacity());
            live.bytes += new_bytes - bytes;
            bytes = new_bytes;
        }
        tokens.insert(live.copy(token, "CSV missing-value text")?);
    }
    Ok(tokens)
}

pub(super) fn na_bytes(tokens: &HashSet<String>) -> u128 {
    set_bytes::<String>(tokens.capacity())
        + tokens.iter().map(|token| token.capacity() as u128).sum::<u128>()
}
