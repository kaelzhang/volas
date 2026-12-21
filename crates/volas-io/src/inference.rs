//! Classify raw CSV tokens and retain the parsed values of the winning dtype.

use std::io::Write;

use volas_core::budget::{
    try_alloc_exact_vec, FundedStrBuilder, FundedValidityBuilder, MemoryHold, MemoryReservation,
    ReservationHashSet,
};
use volas_core::numeric::i64_to_f64_exact;
use volas_core::{
    explicit_infinity, Buffer, Column, Element, FloatNaNMode, Result, StrBuffer, Validity,
};

/// Budget-admitted missing-value vocabulary (both hash table and string heap storage).
pub(super) struct NaVocabulary {
    // Field order is load-bearing (AR7 §5.2): `tokens` drops all `String`s and
    // its hash table strictly before `_strings_hold` refunds the string bytes.
    tokens: ReservationHashSet<String>,
    _strings_hold: MemoryHold,
}

impl NaVocabulary {
    pub(super) fn new(tokens: ReservationHashSet<String>, strings_hold: MemoryHold) -> Self {
        Self {
            tokens,
            _strings_hold: strings_hold,
        }
    }

    pub(super) fn contains(&self, cell: &str) -> bool {
        self.tokens.contains(cell)
    }
}

enum Candidate {
    Pending,
    Int {
        values: Result<Vec<i64>>,
        float_exact: bool,
    },
    Float(Result<Vec<f64>>),
    Bool(Result<Vec<bool>>),
    Text,
}

fn release_vec<T>(vec: Vec<T>, res: &mut MemoryReservation) {
    let freed = (vec.capacity() as u64).saturating_mul(std::mem::size_of::<T>() as u64);
    drop(vec);
    res.shrink(freed);
}

fn release_candidate_result<T>(values: Result<Vec<T>>, res: &mut MemoryReservation) {
    if let Ok(vec) = values {
        release_vec(vec, res);
    }
}

impl Candidate {
    fn push_missing(&mut self) {
        match self {
            Self::Int { values, .. } => push_parsed(values, 0),
            Self::Float(values) => push_parsed(values, 0.0),
            Self::Bool(values) => push_parsed(values, false),
            Self::Pending | Self::Text => {}
        }
    }
}

fn candidate_values<T: Copy>(
    res: &mut MemoryReservation,
    n: usize,
    leading_missing: usize,
    missing: T,
    role: &'static str,
) -> Result<Vec<T>> {
    let mut values = try_alloc_exact_vec::<T>(n, res, role)?;
    values.resize(leading_missing, missing);
    Ok(values)
}

fn push_parsed<T>(values: &mut Result<Vec<T>>, value: T) {
    if let Ok(vec) = values {
        debug_assert!(vec.len() < vec.capacity());
        vec.push(value);
    }
}

fn promote_integers(
    values: Vec<i64>,
    cells: &StrBuffer,
    na: &NaVocabulary,
    res: &mut MemoryReservation,
) -> Result<Vec<f64>> {
    let count = values.len();
    let capacity = values.capacity();
    release_vec(values, res);
    let mut out = try_alloc_exact_vec::<f64>(capacity, res, "CSV float values")?;
    for i in 0..count {
        let cell = cells.get(i);
        let value = if token_is_missing(cell, na) {
            0.0
        } else {
            parse_float(cell.trim()).expect("prefix integer parses as float64")
        };
        out.push(value);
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
    res: &mut MemoryReservation,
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
            candidate.push_missing();
            continue;
        }
        let token = cell.trim();
        candidate = match candidate {
            Candidate::Pending | Candidate::Int { .. } => {
                let prefix_exact = !matches!(candidate, Candidate::Int { float_exact: false, .. });
                if let Some(value) = parse_integer(token) {
                    let mut values = match candidate {
                        Candidate::Int { values, .. } => values,
                        _ => candidate_values(res, n, i, 0, "CSV integer values"),
                    };
                    push_parsed(&mut values, value);
                    Candidate::Int {
                        values,
                        float_exact: prefix_exact && i64_to_f64_exact(value).is_some(),
                    }
                } else if let Some(value) = prefix_exact.then(|| parse_float(token)).flatten() {
                    let mut values = match candidate {
                        Candidate::Int { values, .. } => {
                            values.and_then(|v| promote_integers(v, cells, na, res))
                        }
                        _ => candidate_values(res, n, i, 0.0, "CSV float values"),
                    };
                    push_parsed(&mut values, value);
                    Candidate::Float(values)
                } else if let Candidate::Int { values, .. } = candidate {
                    release_candidate_result(values, res);
                    Candidate::Text
                } else if let Some(value) = boolean_token(token) {
                    let mut values = candidate_values(res, n, i, false, "CSV boolean values");
                    push_parsed(&mut values, value);
                    Candidate::Bool(values)
                } else {
                    Candidate::Text
                }
            }
            Candidate::Float(mut values) => match parse_float(token) {
                Some(value) => {
                    push_parsed(&mut values, value);
                    Candidate::Float(values)
                }
                None => {
                    release_candidate_result(values, res);
                    Candidate::Text
                }
            },
            Candidate::Bool(mut values) => match boolean_token(token) {
                Some(value) => {
                    push_parsed(&mut values, value);
                    Candidate::Bool(values)
                }
                None => {
                    release_candidate_result(values, res);
                    Candidate::Text
                }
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
    res: &mut MemoryReservation,
) -> Result<Validity> {
    input_validity(
        cells.len(),
        missing,
        res,
        cells.iter().map(|cell| !token_is_missing(cell, na)),
    )
}

pub(super) fn input_validity(
    n: usize,
    missing: bool,
    res: &mut MemoryReservation,
    bits: impl Iterator<Item = bool>,
) -> Result<Validity> {
    if !missing {
        return Ok(Validity::dense());
    }
    let mut builder = FundedValidityBuilder::new(n, res);
    builder.extend(bits)?;
    builder.finish()
}

fn publish_vec<T: Element>(
    values: Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Buffer<T>> {
    let bytes = (values.capacity() as u128)
        .saturating_mul(std::mem::size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64;
    let carved = match res.carve_retained(bytes, role) {
        Ok(c) => c,
        Err(err) => {
            release_vec(values, res);
            return Err(err);
        }
    };
    Buffer::try_from_vec_with_reservation(values, carved)
}

pub(super) fn infer_column_in(
    cells: StrBuffer,
    na: &NaVocabulary,
    mode: FloatNaNMode,
    res: &mut MemoryReservation,
) -> Result<Column> {
    let n = cells.len();
    if n == 0 {
        return Column::from_str_buffer(cells, Validity::dense());
    }
    // A refused candidate retains its error while classification continues.
    // Text can still use the original buffer within the same budget.
    let (candidate, missing, dropped_bytes) = classify(&cells, na, res);
    match candidate {
        Candidate::Int { values, .. } => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, res)?;
            drop(cells);
            let buf = publish_vec(values, res, "CSV integer values")?;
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
            let valid = input_validity(n, needs_mask, res, present())?;
            drop(cells);
            let buf = publish_vec(values, res, "CSV float values")?;
            Column::from_f64_buffer(buf, valid)
        }
        Candidate::Pending => {
            let valid = token_validity(&cells, na, missing, res)?;
            drop(cells);
            let values = candidate_values(res, n, n, 0.0, "CSV float values")?;
            let buf = publish_vec(values, res, "CSV float values")?;
            Column::from_f64_buffer(buf, valid)
        }
        Candidate::Bool(values) => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, res)?;
            drop(cells);
            let buf = publish_vec(values, res, "CSV boolean values")?;
            Column::from_bool_buffer(buf, valid)
        }
        Candidate::Text => {
            let valid = token_validity(&cells, na, missing, res)?;
            if dropped_bytes == 0 {
                return Column::from_str_buffer(cells, valid);
            }
            let payload = cells.buffers().1.len() - dropped_bytes;
            let mut builder = FundedStrBuilder::try_with_capacity(n, payload, res)?;
            for (i, cell) in cells.iter().enumerate() {
                if valid.is_valid(i) {
                    builder.try_push(cell)?;
                } else {
                    builder.try_push("")?;
                }
            }
            drop(cells);
            let str_buf = builder.finish()?;
            Column::from_str_buffer(str_buf, valid)
        }
    }
}
