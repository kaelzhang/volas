//! Streaming record decoding backed by admitted containers.

use std::cell::Cell;
use std::io::{self, Read};
use std::path::Path;

use volas_core::materialization::{AdmittedHashMap, AdmittedString, AdmittedVec, AllocSink};
use volas_core::{Result, VolasError};

use crate::error::IoError;

const CHUNK: usize = 8 * 1024;

/// The tokenizer's input is bounded independently of the length of a record.
/// The unescaped row and its field ends are reused until decoding is complete.
pub(super) struct Records<'a, R> {
    reader: R,
    path: Option<&'a Path>,
    delimiter: u8,
    input: AdmittedVec<u8>,
    start: usize,
    end: usize,
    eof: bool,
    ordinal: u64,
    line: u64,
    after_cr: bool,
    output: AdmittedVec<u8>,
    output_len: usize,
    ends: AdmittedVec<usize>,
    fields: usize,
}

impl<'a, R: Read> Records<'a, R> {
    pub(super) fn new(
        reader: R,
        path: Option<&'a Path>,
        delimiter: u8,
        sink: &mut AllocSink<'_, '_>,
    ) -> std::result::Result<Self, IoError> {
        let mut input = sink.vec(CHUNK)?;
        for _ in 0..CHUNK {
            input.try_push(0, sink)?;
        }
        let output = sink.vec(128)?;
        let ends = sink.vec(16)?;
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
        if records.input.as_slice()[..records.end].starts_with(BOM) {
            records.start = BOM.len();
        }
        Ok(records)
    }

    fn refill(&mut self, minimum: usize) -> std::result::Result<(), IoError> {
        self.start = 0;
        self.end = 0;
        while !self.eof && self.end < minimum {
            match self.reader.read(&mut self.input.as_mut_slice()[self.end..]) {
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
        let byte = self.input.as_slice()[self.start];
        self.start += 1;
        self.line += u64::from(byte == b'\r' || (byte == b'\n' && !self.after_cr));
        self.after_cr = byte == b'\r';
        Ok(Some(byte))
    }

    pub(super) fn next(
        &mut self,
        context: &'static str,
        sink: &mut AllocSink<'_, '_>,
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
                        location.error(context, format_args!("unterminated quoted field")).into()
                    );
                }
                (Quoted, Some(b'"')) => state = AfterQuote,
                (Quoted, Some(value)) => {
                    write_token(
                        &mut self.output,
                        &mut self.output_len,
                        value,
                        sink,
                        "CSV record bytes",
                    )?;
                }
                (AfterQuote, Some(b'"')) => {
                    write_token(
                        &mut self.output,
                        &mut self.output_len,
                        b'"',
                        sink,
                        "CSV record bytes",
                    )?;
                    state = Quoted;
                }
                (_, None | Some(b'\r' | b'\n')) => {
                    write_token(
                        &mut self.ends,
                        &mut self.fields,
                        self.output_len,
                        sink,
                        "CSV field ends",
                    )?;
                    break;
                }
                (_, Some(value)) if value == self.delimiter => {
                    write_token(
                        &mut self.ends,
                        &mut self.fields,
                        self.output_len,
                        sink,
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
                        sink,
                        "CSV record bytes",
                    )?;
                    state = Unquoted;
                }
            }
            byte = self.read_byte()?;
        }

        let invalid = || location.error(context, format_args!("invalid UTF-8 in CSV field"));
        let text = std::str::from_utf8(&self.output.as_slice()[..self.output_len])
            .map_err(|_| invalid())?;
        let ends = &self.ends.as_slice()[..self.fields];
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
    values: &mut AdmittedVec<T>,
    used: &mut usize,
    value: T,
    sink: &mut AllocSink<'_, '_>,
    role: &'static str,
) -> Result<()> {
    if let Some(slot) = values.as_mut_slice().get_mut(*used) {
        *slot = value;
    } else {
        values.try_push(value, &mut sink.with_role(role))?;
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

fn push_usize(
    out: &mut AdmittedString,
    mut n: usize,
    sink: &mut AllocSink<'_, '_>,
) -> Result<()> {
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
    out.try_push_str(text, sink)
}

pub(super) fn copy_string(
    value: &str,
    sink: &mut AllocSink<'_, '_>,
    role: &'static str,
) -> Result<AdmittedString> {
    let mut text_sink = sink.with_role(role);
    let mut out = text_sink.string(value.len())?;
    out.try_push_str(value, &mut text_sink)?;
    Ok(out)
}

pub(super) fn positional_names(
    count: usize,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<AdmittedString>> {
    let mut names = sink.with_role("CSV header names").vec(count)?;
    for i in 0..count {
        let mut text_sink = sink.with_role("CSV header text");
        let mut name = text_sink.string(digits(i))?;
        push_usize(&mut name, i, &mut text_sink)?;
        drop(text_sink);
        names.try_push(name, &mut sink.with_role("CSV header names"))?;
    }
    Ok(names)
}

fn deduplicate_header(
    name: &str,
    suffixes: &AdmittedHashMap<&str, Cell<usize>>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Option<AdmittedString>> {
    let Some(next) = suffixes.get(name) else {
        return Ok(None);
    };
    let mut suffix = next.get();
    if suffix == 0 {
        next.set(1);
        return Ok(None);
    }
    let mut text_sink = sink.with_role("CSV header text");
    loop {
        let mut candidate = text_sink.string(name.len() + 1 + digits(suffix))?;
        candidate.try_push_str(name, &mut text_sink)?;
        candidate.try_push('.', &mut text_sink)?;
        push_usize(&mut candidate, suffix, &mut text_sink)?;
        suffix += 1;
        if suffixes.get(candidate.as_str()).is_none() {
            next.set(suffix);
            return Ok(Some(candidate));
        }
    }
}

/// Disambiguate repeats while leaving each explicit first occurrence in place.
pub(super) fn column_names(
    record: &Record<'_>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<(AdmittedVec<AdmittedString>, AdmittedVec<bool>)> {
    let count = record.len();
    let mut names = sink.with_role("CSV header names").vec(count)?;
    let mut blanks = sink.with_role("CSV blank headers").vec(count)?;
    let mut suffixes: AdmittedHashMap<&str, Cell<usize>> =
        sink.with_role("CSV header lookup").hash_map(count)?;
    for name in record.iter().filter(|name| !name.is_empty()) {
        if suffixes.get(name).is_none() {
            suffixes.try_insert(name, Cell::new(0), &mut sink.with_role("CSV header lookup"))?;
        }
    }
    for name in record.iter() {
        blanks.try_push(name.is_empty(), &mut sink.with_role("CSV blank headers"))?;
        let resolved = match deduplicate_header(name, &suffixes, sink)? {
            Some(deduped) => deduped,
            None => copy_string(name, sink, "CSV header text")?,
        };
        names.try_push(resolved, &mut sink.with_role("CSV header names"))?;
    }
    // Assign placeholders only after explicit names, so "Unnamed: N" in the
    // source keeps its spelling and the placeholder takes a free suffix.
    for (i, name) in names
        .as_mut_slice()
        .iter_mut()
        .enumerate()
        .filter(|(_, name)| name.is_empty())
    {
        let placeholder = {
            let mut text_sink = sink.with_role("CSV header text");
            let mut s = text_sink.string("Unnamed: ".len() + digits(i))?;
            s.try_push_str("Unnamed: ", &mut text_sink)?;
            push_usize(&mut s, i, &mut text_sink)?;
            s
        };
        *name = match deduplicate_header(placeholder.as_str(), &suffixes, sink)? {
            Some(deduped) => deduped,
            None => placeholder,
        };
    }
    Ok((names, blanks))
}
