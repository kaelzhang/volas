//! Classify raw CSV tokens and retain the parsed values of the winning dtype.

use std::io::Write;

use volas_core::materialization::{
    capacity_overflow, AdmittedHashSet, AdmittedVec, AdmittedWorkspace, AllocationOwner,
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
    fn push_missing(&mut self, ws: &AdmittedWorkspace) {
        match self {
            Self::Int { values, .. } => push_parsed(values, 0, ws),
            Self::Float(values) => push_parsed(values, 0.0, ws),
            Self::Bool(values) => push_parsed(values, false, ws),
            Self::Pending | Self::Text => {}
        }
    }
}

fn candidate_values<T: Copy>(
    ws: &AdmittedWorkspace,
    n: usize,
    leading_missing: usize,
    missing: T,
    role: &'static str,
) -> Result<AdmittedVec<T>> {
    let role_ws = ws.with_role(role);
    let mut values = role_ws.vec(n)?;
    for _ in 0..leading_missing {
        values.try_push(missing, &role_ws)?;
    }
    Ok(values)
}

fn push_parsed<T>(values: &mut Result<AdmittedVec<T>>, value: T, ws: &AdmittedWorkspace) {
    if let Ok(vec) = values {
        if let Err(err) = vec.try_push(value, ws) {
            *values = Err(err);
        }
    }
}

fn promote_integers(
    values: AdmittedVec<i64>,
    cells: &StrBuffer,
    na: &NaVocabulary,
    ws: &AdmittedWorkspace,
) -> Result<AdmittedVec<f64>> {
    let count = values.len();
    let capacity = values.capacity();
    drop(values);
    let float_ws = ws.with_role("CSV float values");
    let mut out = float_ws.vec::<f64>(capacity)?;
    for i in 0..count {
        let cell = cells.get(i);
        let value = if token_is_missing(cell, na) {
            0.0
        } else {
            parse_float(cell.trim()).expect("prefix integer parses as float64")
        };
        out.try_push(value, &float_ws)?;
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
    ws: &AdmittedWorkspace,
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
            candidate.push_missing(ws);
            continue;
        }
        let token = cell.trim();
        candidate = match candidate {
            Candidate::Pending | Candidate::Int { .. } => {
                let prefix_exact = !matches!(candidate, Candidate::Int { float_exact: false, .. });
                if let Some(value) = parse_integer(token) {
                    let mut values = match candidate {
                        Candidate::Int { values, .. } => values,
                        _ => candidate_values(ws, n, i, 0, "CSV integer values"),
                    };
                    push_parsed(&mut values, value, &ws.with_role("CSV integer values"));
                    Candidate::Int {
                        values,
                        float_exact: prefix_exact && i64_to_f64_exact(value).is_some(),
                    }
                } else if let Some(value) = prefix_exact.then(|| parse_float(token)).flatten() {
                    let mut values = match candidate {
                        Candidate::Int { values, .. } => {
                            values.and_then(|v| promote_integers(v, cells, na, ws))
                        }
                        _ => candidate_values(ws, n, i, 0.0, "CSV float values"),
                    };
                    push_parsed(&mut values, value, &ws.with_role("CSV float values"));
                    Candidate::Float(values)
                } else if let Candidate::Int { .. } = candidate {
                    Candidate::Text
                } else if let Some(value) = boolean_token(token) {
                    let mut values = candidate_values(ws, n, i, false, "CSV boolean values");
                    push_parsed(&mut values, value, &ws.with_role("CSV boolean values"));
                    Candidate::Bool(values)
                } else {
                    Candidate::Text
                }
            }
            Candidate::Float(mut values) => match parse_float(token) {
                Some(value) => {
                    push_parsed(&mut values, value, &ws.with_role("CSV float values"));
                    Candidate::Float(values)
                }
                None => Candidate::Text,
            },
            Candidate::Bool(mut values) => match boolean_token(token) {
                Some(value) => {
                    push_parsed(&mut values, value, &ws.with_role("CSV boolean values"));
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
    ws: &AdmittedWorkspace,
) -> Result<Validity> {
    input_validity(
        cells.len(),
        missing,
        ws,
        cells.iter().map(|cell| !token_is_missing(cell, na)),
    )
}

pub(super) fn input_validity(
    n: usize,
    missing: bool,
    ws: &AdmittedWorkspace,
    bits: impl Iterator<Item = bool>,
) -> Result<Validity> {
    if !missing {
        return Ok(Validity::dense());
    }
    let word_count = n.div_ceil(64);
    let validity_ws = ws.with_role("CSV validity");
    let mut words = validity_ws.vec::<u64>(word_count)?;
    for _ in 0..word_count {
        words.try_push(0, &validity_ws)?;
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
    Validity::from_admitted_words(words, n, &validity_ws)
}

pub(super) fn infer_column_in_budget(
    cells: StrBuffer,
    na: &NaVocabulary,
    mode: FloatNaNMode,
    ws: &AdmittedWorkspace,
) -> Result<Column> {
    let n = cells.len();
    if n == 0 {
        return Column::from_str_buffer(cells, Validity::dense());
    }
    // A refused candidate retains its error while classification continues.
    // Text can still use the original buffer within the same budget.
    let (candidate, missing, dropped_bytes) = classify(&cells, na, ws);
    match candidate {
        Candidate::Int { values, .. } => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, ws)?;
            let buf = Buffer::from_admitted(values, &ws.with_role("CSV integer values"))?;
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
            let valid = input_validity(n, needs_mask, ws, present())?;
            let buf = Buffer::from_admitted(values, &ws.with_role("CSV float values"))?;
            Column::from_f64_buffer(buf, valid)
        }
        Candidate::Pending => {
            let valid = token_validity(&cells, na, missing, ws)?;
            let values = candidate_values(ws, n, n, 0.0, "CSV float values")?;
            let buf = Buffer::from_admitted(values, &ws.with_role("CSV float values"))?;
            Column::from_f64_buffer(buf, valid)
        }
        Candidate::Bool(values) => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, ws)?;
            let buf = Buffer::from_admitted(values, &ws.with_role("CSV boolean values"))?;
            Column::from_bool_buffer(buf, valid)
        }
        Candidate::Text => {
            let valid = token_validity(&cells, na, missing, ws)?;
            if dropped_bytes == 0 {
                return Column::from_str_buffer(cells, valid);
            }
            let payload = cells.buffers().1.len() - dropped_bytes;
            let offset_ws = ws.with_role("CSV rewritten offsets");
            let data_ws = ws.with_role("CSV rewritten text");
            let offsets_len = n
                .checked_add(1)
                .ok_or_else(|| capacity_overflow("CSV rewritten offsets"))?;
            let mut offsets = offset_ws.vec::<i64>(offsets_len)?;
            offsets.try_push(0, &offset_ws)?;
            let mut data = data_ws.vec::<u8>(payload)?;
            for (i, cell) in cells.iter().enumerate() {
                if valid.is_valid(i) {
                    data.try_extend_from_slice(cell.as_bytes(), &data_ws)?;
                }
                let offset = i64::try_from(data.len())
                    .map_err(|_| capacity_overflow("CSV rewritten offsets"))?;
                offsets.try_push(offset, &offset_ws)?;
            }
            let str_buf = StrBuffer::try_from_buffers(
                Buffer::from_admitted(offsets, &offset_ws)?,
                Buffer::from_admitted(data, &data_ws)?,
                &valid,
            )?;
            Column::from_str_buffer(str_buf, valid)
        }
    }
}
