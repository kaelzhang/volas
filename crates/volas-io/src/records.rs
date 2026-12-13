//! Streaming record decoding and allocation accounting for CSV materialization.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::io::{self, Read};
use std::path::Path;

use csv_core::{ReadRecordResult, Reader, ReaderBuilder};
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
    tokenizer: Reader,
    input: Vec<u8>,
    start: usize,
    end: usize,
    eof: bool,
    first: bool,
    ordinal: u64,
    line: u64,
    after_cr: bool,
    output: Vec<u8>,
    ends: Vec<usize>,
}

impl<'a, R: Read> Records<'a, R> {
    pub(super) fn new(reader: R, path: &'a Path, delimiter: u8, live: &mut Live) -> Result<Self> {
        let mut input = live.vec(CHUNK, "CSV input bytes")?;
        let mut output = live.vec(128, "CSV record bytes")?;
        let mut ends = live.vec(16, "CSV field ends")?;
        input.resize(CHUNK, 0);
        output.resize(output.capacity(), 0);
        ends.resize(ends.capacity(), 0);
        Ok(Self {
            reader,
            path,
            tokenizer: ReaderBuilder::new().delimiter(delimiter).build(),
            input,
            start: 0,
            end: 0,
            eof: false,
            first: true,
            ordinal: 0,
            line: 1,
            after_cr: false,
            output,
            ends,
        })
    }

    fn refill(&mut self) -> Result<()> {
        self.start = 0;
        self.end = 0;
        // Give csv-core the full UTF-8 BOM and at least one byte after it, even on a
        // reader that yields one byte at a time: csv-core strips the BOM and reads an
        // empty remainder as the end of input. Later refills pass every short read through.
        let minimum = if self.first { 4 } else { 1 };
        while !self.eof && self.end < minimum {
            match self.reader.read(&mut self.input[self.end..]) {
                Ok(0) => self.eof = true,
                Ok(n) => self.end += n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(VolasError::io(&error, self.path)),
            }
        }
        self.first = false;
        Ok(())
    }

    pub(super) fn next(&mut self, live: &mut Live, context: &'static str) -> Result<Option<Record<'_>>> {
        let mut bytes = 0;
        let mut fields = 0;
        let mut record_line = None;
        let mut start_of_file = self.first;
        loop {
            if self.start == self.end && !self.eof {
                self.refill()?;
            }
            let (state, consumed, written, counted) = self.tokenizer.read_record(
                &self.input[self.start..self.end],
                &mut self.output[bytes..],
                &mut self.ends[fields..],
            );
            let mut input = &self.input[self.start..self.start + consumed];
            if start_of_file {
                input = input.strip_prefix(b"\xef\xbb\xbf").unwrap_or(input);
                start_of_file = false;
            }
            // csv-core discards leading blank lines. Count those separately
            // to locate the first byte of the record, including an opening quote.
            if record_line.is_none() {
                let blank = input.iter().take_while(|&&b| matches!(b, b'\r' | b'\n')).count();
                advance_lines(&input[..blank], &mut self.line, &mut self.after_cr);
                input = &input[blank..];
                if !input.is_empty() {
                    record_line = Some(self.line);
                }
            }
            advance_lines(input, &mut self.line, &mut self.after_cr);
            self.start += consumed;
            bytes += written;
            fields += counted;
            match state {
                ReadRecordResult::InputEmpty => {}
                ReadRecordResult::OutputFull => {
                    let capacity = self.output.capacity().saturating_mul(2);
                    live.reserve(&mut self.output, capacity, "CSV record bytes")?;
                    self.output.resize(self.output.capacity(), 0);
                }
                ReadRecordResult::OutputEndsFull => {
                    let capacity = self.ends.capacity().saturating_mul(2);
                    live.reserve(&mut self.ends, capacity, "CSV field ends")?;
                    self.ends.resize(self.ends.capacity(), 0);
                }
                ReadRecordResult::Record => {
                    self.ordinal += 1;
                    let location = Location { ordinal: self.ordinal, line: record_line.unwrap_or(self.line) };
                    let invalid = || location.error(context, format_args!("invalid UTF-8 in CSV field"));
                    let text = std::str::from_utf8(&self.output[..bytes]).map_err(|_| invalid())?;
                    let ends = &self.ends[..fields];
                    if ends.iter().any(|&end| !text.is_char_boundary(end)) {
                        return Err(invalid());
                    }
                    return Ok(Some(Record { text, ends, location }));
                }
                ReadRecordResult::End => return Ok(None),
            }
        }
    }

    pub(super) fn finish(self, live: &mut Live) -> Result<()> {
        live.release(vec_bytes(&self.input) + vec_bytes(&self.output) + vec_bytes(&self.ends))
    }
}

// Match the tokenizer's CR/LF/CRLF dialect, including pairs split across reads.
fn advance_lines(input: &[u8], line: &mut u64, after_cr: &mut bool) {
    let mut count = 0;
    let mut cr = *after_cr;
    for &byte in input {
        count += u64::from(byte == b'\r' || (byte == b'\n' && !cr));
        cr = byte == b'\r';
    }
    *line += count;
    *after_cr = cr;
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
