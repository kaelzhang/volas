//! Classify raw CSV tokens and retain the parsed values of the winning dtype.

use std::io::Write;

use volas_core::materialization::{
    capacity_overflow, AdmittedHashSet, AdmittedVec, AllocSink, AllocationOwner,
};
use volas_core::numeric::i64_to_f64_exact;
use volas_core::{explicit_infinity, Buffer, Column, FloatNaNMode, Result, StrBuffer, Validity};

/// Budget-admitted missing-value vocabulary (both hash table and string heap storage).
pub(super) struct NaVocabulary {
    tokens: AdmittedHashSet<String>,
    _owners: AdmittedVec<AllocationOwner>,
}

impl NaVocabulary {
    pub(super) fn new(
        tokens: AdmittedHashSet<String>,
        owners: AdmittedVec<AllocationOwner>,
    ) -> Self {
        Self {
            tokens,
            _owners: owners,
        }
    }

    pub(super) fn contains(&self, cell: &str) -> bool {
        self.tokens.contains(cell)
    }
}

enum Candidate {
    Pending,
    Int {
        values: Result<AdmittedVec<i64>>,
        float_exact: bool,
    },
    Float(Result<AdmittedVec<f64>>),
    Bool(Result<AdmittedVec<bool>>),
    Text,
}

impl Candidate {
    fn push_missing(&mut self, sink: &mut AllocSink<'_, '_>) {
        match self {
            Self::Int { values, .. } => push_parsed(values, 0, sink),
            Self::Float(values) => push_parsed(values, 0.0, sink),
            Self::Bool(values) => push_parsed(values, false, sink),
            Self::Pending | Self::Text => {}
        }
    }
}

fn candidate_values<T: Copy>(
    sink: &mut AllocSink<'_, '_>,
    n: usize,
    leading_missing: usize,
    missing: T,
    role: &'static str,
) -> Result<AdmittedVec<T>> {
    let mut role_sink = sink.with_role(role);
    let mut values = role_sink.vec(n)?;
    for _ in 0..leading_missing {
        values.try_push(missing, &mut role_sink)?;
    }
    Ok(values)
}

fn push_parsed<T>(values: &mut Result<AdmittedVec<T>>, value: T, sink: &mut AllocSink<'_, '_>) {
    if let Ok(vec) = values {
        if let Err(err) = vec.try_push(value, sink) {
            *values = Err(err);
        }
    }
}

fn promote_integers(
    values: AdmittedVec<i64>,
    cells: &StrBuffer,
    na: &NaVocabulary,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<f64>> {
    let count = values.len();
    let capacity = values.capacity();
    drop(values);
    let mut float_sink = sink.with_role("CSV float values");
    let mut out = float_sink.vec::<f64>(capacity)?;
    for i in 0..count {
        let cell = cells.get(i);
        let value = if token_is_missing(cell, na) {
            0.0
        } else {
            parse_float(cell.trim()).expect("prefix integer parses as float64")
        };
        out.try_push(value, &mut float_sink)?;
    }
    Ok(out)
}

/// Match a decoded field before trimming it for numeric, boolean or date parsing.
pub(super) fn token_is_missing(cell: &str, na: &NaVocabulary) -> bool {
    cell.is_empty() || na.contains(cell)
}

fn classify(
    cells: &StrBuffer,
    na: &NaVocabulary,
    sink: &mut AllocSink<'_, '_>,
) -> (Candidate, bool, usize) {
    let n = cells.len();
    let mut candidate = Candidate::Pending;
    let mut missing = false;
    let mut dropped_bytes = 0;
    for (i, cell) in cells.iter().enumerate() {
        // Missing markers match raw tokens. Only present numbers and booleans are trimmed.
        if token_is_missing(cell, na) {
            missing = true;
            dropped_bytes += cell.len();
            candidate.push_missing(sink);
            continue;
        }
        let token = cell.trim();
        candidate = match candidate {
            Candidate::Pending | Candidate::Int { .. } => {
                let prefix_exact = !matches!(candidate, Candidate::Int { float_exact: false, .. });
                if let Some(value) = parse_integer(token) {
                    let mut values = match candidate {
                        Candidate::Int { values, .. } => values,
                        _ => candidate_values(sink, n, i, 0, "CSV integer values"),
                    };
                    push_parsed(&mut values, value, &mut sink.with_role("CSV integer values"));
                    Candidate::Int {
                        values,
                        float_exact: prefix_exact && i64_to_f64_exact(value).is_some(),
                    }
                } else if let Some(value) = prefix_exact.then(|| parse_float(token)).flatten() {
                    let mut values = match candidate {
                        Candidate::Int { values, .. } => {
                            values.and_then(|v| promote_integers(v, cells, na, sink))
                        }
                        _ => candidate_values(sink, n, i, 0.0, "CSV float values"),
                    };
                    push_parsed(&mut values, value, &mut sink.with_role("CSV float values"));
                    Candidate::Float(values)
                } else if let Candidate::Int { .. } = candidate {
                    Candidate::Text
                } else if let Some(value) = boolean_token(token) {
                    let mut values = candidate_values(sink, n, i, false, "CSV boolean values");
                    push_parsed(&mut values, value, &mut sink.with_role("CSV boolean values"));
                    Candidate::Bool(values)
                } else {
                    Candidate::Text
                }
            }
            Candidate::Float(mut values) => match parse_float(token) {
                Some(value) => {
                    push_parsed(&mut values, value, &mut sink.with_role("CSV float values"));
                    Candidate::Float(values)
                }
                None => Candidate::Text,
            },
            Candidate::Bool(mut values) => match boolean_token(token) {
                Some(value) => {
                    push_parsed(&mut values, value, &mut sink.with_role("CSV boolean values"));
                    Candidate::Bool(values)
                }
                None => Candidate::Text,
            },
            Candidate::Text => Candidate::Text,
        };
    }
    (candidate, missing, dropped_bytes)
}

fn boolean_token(t: &str) -> Option<bool> {
    if t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_integer(token: &str) -> Option<i64> {
    token.parse().ok()
}

/// Integer literals must agree with the float's exact decimal expansion.
/// Decimal and exponent literals use float precision, and finite decimal
/// tokens that overflow `f64` fall back to text instead of becoming `±inf`.
/// Only NA tokens are missing.
pub(super) fn parse_float(t: &str) -> Option<f64> {
    match t {
        "1.#IND" | "1.#QNAN" => return Some(f64::NAN),
        "-1.#IND" | "-1.#QNAN" => return Some(-f64::NAN),
        _ => {}
    }
    let x = t.parse::<f64>().ok()?;
    if x.is_infinite() && !explicit_infinity(t) {
        return None;
    }
    let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Some(x);
    }
    let magnitude = digits.trim_start_matches('0');
    let magnitude = if magnitude.is_empty() { "0" } else { magnitude };
    // A finite f64 has at most 309 integer digits.
    let mut exact = [0; 309];
    let mut tail = exact.as_mut_slice();
    write!(tail, "{:.0}", x.abs()).expect("float integer spelling fits the scratch buffer");
    let len = 309 - tail.len();
    (&exact[..len] == magnitude.as_bytes()).then_some(x)
}

fn token_validity(
    cells: &StrBuffer,
    na: &NaVocabulary,
    missing: bool,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Validity> {
    input_validity(
        cells.len(),
        missing,
        sink,
        cells.iter().map(|cell| !token_is_missing(cell, na)),
    )
}

pub(super) fn input_validity(
    n: usize,
    missing: bool,
    sink: &mut AllocSink<'_, '_>,
    bits: impl Iterator<Item = bool>,
) -> Result<Validity> {
    if !missing {
        return Ok(Validity::dense());
    }
    let word_count = n.div_ceil(64);
    let mut validity_sink = sink.with_role("CSV validity");
    let mut words = validity_sink.vec::<u64>(word_count)?;
    for _ in 0..word_count {
        words.try_push(0, &mut validity_sink)?;
    }
    let slice = words.as_mut_slice();
    for (i, is_valid) in bits.enumerate() {
        if i >= n {
            break;
        }
        if is_valid {
            slice[i / 64] |= 1u64 << (i % 64);
        }
    }
    Validity::from_admitted_words(words, n, &mut validity_sink)
}

pub(super) fn infer_column_in(
    cells: StrBuffer,
    na: &NaVocabulary,
    mode: FloatNaNMode,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let n = cells.len();
    if n == 0 {
        return Column::from_str_buffer(cells, Validity::dense());
    }
    // A refused candidate retains its error while classification continues.
    // Text can still use the original buffer within the same budget.
    let (candidate, missing, dropped_bytes) = classify(&cells, na, sink);
    match candidate {
        Candidate::Int { values, .. } => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, sink)?;
            let buf = Buffer::from_admitted(values, &mut sink.with_role("CSV integer values"))?;
            Column::from_i64_buffer(buf, valid)
        }
        Candidate::Float(values) => {
            let values = values?;
            let present = || {
                cells
                    .iter()
                    .zip(values.as_slice())
                    .map(|(cell, &x)| !token_is_missing(cell, na) && !mode.is_na(x))
            };
            let needs_mask =
                missing || (mode == FloatNaNMode::AsNA && present().any(|valid| !valid));
            let valid = input_validity(n, needs_mask, sink, present())?;
            let buf = Buffer::from_admitted(values, &mut sink.with_role("CSV float values"))?;
            Column::from_f64_buffer(buf, valid)
        }
        Candidate::Pending => {
            let valid = token_validity(&cells, na, missing, sink)?;
            let values = candidate_values(sink, n, n, 0.0, "CSV float values")?;
            let buf = Buffer::from_admitted(values, &mut sink.with_role("CSV float values"))?;
            Column::from_f64_buffer(buf, valid)
        }
        Candidate::Bool(values) => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, sink)?;
            let buf = Buffer::from_admitted(values, &mut sink.with_role("CSV boolean values"))?;
            Column::from_bool_buffer(buf, valid)
        }
        Candidate::Text => {
            let valid = token_validity(&cells, na, missing, sink)?;
            if dropped_bytes == 0 {
                return Column::from_str_buffer(cells, valid);
            }
            let payload = cells.buffers().1.len() - dropped_bytes;
            let offsets_len = n
                .checked_add(1)
                .ok_or_else(|| capacity_overflow("CSV rewritten offsets"))?;
            let mut offsets = sink.with_role("CSV rewritten offsets").vec::<i64>(offsets_len)?;
            offsets.try_push(0, &mut sink.with_role("CSV rewritten offsets"))?;
            let mut data = sink.with_role("CSV rewritten text").vec::<u8>(payload)?;
            for (i, cell) in cells.iter().enumerate() {
                if valid.is_valid(i) {
                    data.try_extend_from_slice(
                        cell.as_bytes(),
                        &mut sink.with_role("CSV rewritten text"),
                    )?;
                }
                let offset = i64::try_from(data.len())
                    .map_err(|_| capacity_overflow("CSV rewritten offsets"))?;
                offsets.try_push(offset, &mut sink.with_role("CSV rewritten offsets"))?;
            }
            let offsets_buf =
                Buffer::from_admitted(offsets, &mut sink.with_role("CSV rewritten offsets"))?;
            let data_buf = Buffer::from_admitted(data, &mut sink.with_role("CSV rewritten text"))?;
            let str_buf = StrBuffer::try_from_buffers(offsets_buf, data_buf, &valid)?;
            Column::from_str_buffer(str_buf, valid)
        }
    }
}
