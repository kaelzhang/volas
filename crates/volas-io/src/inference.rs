//! Classify raw CSV tokens and retain the parsed values of the winning dtype.

use std::collections::HashSet;
use std::io::Write;

use volas_core::numeric::i64_to_f64_exact;
use volas_core::{
    explicit_infinity, Column, FloatNaNMode, Result, StrBuffer, StrBufferBuilder, Validity,
    BUFFER_OWNER_BYTES, VALIDITY_OWNER_BYTES,
};

use crate::records::{vec_bytes, Live};

enum Candidate {
    Pending,
    Int { values: Result<Vec<i64>>, float_exact: bool },
    Float(Result<Vec<f64>>),
    Bool(Result<Vec<bool>>),
    Text,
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
    live: &mut Live, n: usize, leading_missing: usize, missing: T, role: &'static str,
) -> Result<Vec<T>> {
    let mut values = live.vec(n, role)?;
    values.resize(leading_missing, missing);
    Ok(values)
}

fn push_parsed<T>(values: &mut Result<Vec<T>>, value: T) {
    if let Ok(values) = values {
        values.push(value);
    }
}

fn discard<T>(values: Result<Vec<T>>, live: &mut Live) -> Result<Candidate> {
    if let Ok(values) = values {
        let bytes = vec_bytes(&values);
        drop(values);
        live.release(bytes)?;
    }
    Ok(Candidate::Text)
}

fn promote_integers(mut values: Vec<i64>, cells: &StrBuffer, na: &HashSet<String>) -> Vec<f64> {
    for (i, word) in values.iter_mut().enumerate() {
        let value = if *word != 0 {
            *word as f64
        } else {
            let cell = cells.get(i);
            if token_is_missing(cell, na) {
                0.0
            } else if cell.trim_start().starts_with('-') {
                -0.0
            } else {
                0.0
            }
        };
        *word = value.to_bits() as i64;
    }
    const {
        assert!(size_of::<i64>() == size_of::<f64>());
        assert!(align_of::<i64>() == align_of::<f64>());
    }
    let (ptr, len, capacity) = values.into_raw_parts();
    // SAFETY: each initialized word holds f64 bits. The equal size and alignment
    // preserve the allocation layout, and the new vector takes sole ownership.
    unsafe { Vec::from_raw_parts(ptr.cast::<f64>(), len, capacity) }
}

/// Match a decoded field before trimming it for numeric, boolean or date parsing.
pub(super) fn token_is_missing(cell: &str, na: &HashSet<String>) -> bool {
    cell.is_empty() || na.contains(cell)
}

fn classify(cells: &StrBuffer, na: &HashSet<String>, live: &mut Live) -> Result<(Candidate, bool, usize)> {
    let n = cells.len();
    let mut candidate = Candidate::Pending;
    let mut missing = false;
    let mut dropped_bytes = 0;
    for (i, cell) in cells.iter().enumerate() {
        #[cfg(test)]
        tests::phase(tests::Phase::Classifying(i));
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
                        _ => candidate_values(live, n, i, 0, "CSV integer values"),
                    };
                    push_parsed(&mut values, value);
                    Candidate::Int { values, float_exact: prefix_exact && i64_to_f64_exact(value).is_some() }
                } else if let Some(value) = prefix_exact.then(|| parse_float(token)).flatten() {
                    let mut values = match candidate {
                        Candidate::Int { values, .. } => values.map(|values| promote_integers(values, cells, na)),
                        _ => candidate_values(live, n, i, 0.0, "CSV float values"),
                    };
                    push_parsed(&mut values, value);
                    Candidate::Float(values)
                } else if let Candidate::Int { values, .. } = candidate {
                    discard(values, live)?
                } else if let Some(value) = boolean_token(token) {
                    let mut values = candidate_values(live, n, i, false, "CSV boolean values");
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
                None => discard(values, live)?,
            },
            Candidate::Bool(mut values) => match boolean_token(token) {
                Some(value) => {
                    push_parsed(&mut values, value);
                    Candidate::Bool(values)
                }
                None => discard(values, live)?,
            },
            Candidate::Text => Candidate::Text,
        };
    }
    Ok((candidate, missing, dropped_bytes))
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
    #[cfg(test)]
    tests::record(tests::Numeric::Integer, token);
    token.parse().ok()
}

/// Integer literals must agree with the float's exact decimal expansion.
/// Decimal and exponent literals use float precision, and finite decimal
/// tokens that overflow `f64` fall back to text instead of becoming `±inf`.
/// Only NA tokens are missing.
pub(super) fn parse_float(t: &str) -> Option<f64> {
    #[cfg(test)]
    tests::record(tests::Numeric::Float, t);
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

fn token_validity(cells: &StrBuffer, na: &HashSet<String>, missing: bool, live: &mut Live) -> Result<Validity> {
    input_validity(cells.len(), missing, live, cells.iter().map(|cell| !token_is_missing(cell, na)))
}

pub(super) fn input_validity(n: usize, missing: bool, live: &mut Live, bits: impl Iterator<Item = bool>) -> Result<Validity> {
    if !missing {
        return Ok(Validity::dense());
    }
    let bytes =
        n.div_ceil(64) as u128 * size_of::<u64>() as u128 + BUFFER_OWNER_BYTES + VALIDITY_OWNER_BYTES;
    live.retain(n, bytes, "CSV validity")?;
    Validity::from_valid_iter(n, bits)
}

pub(super) fn infer_column_in_budget(
    cells: StrBuffer, na: &HashSet<String>, mode: FloatNaNMode, live: &mut Live, raw_bytes: u128,
) -> Result<Column> {
    let n = cells.len();
    if n == 0 {
        return Column::from_str_buffer(cells, Validity::dense());
    }
    // A refused candidate retains its error while classification continues.
    // Text can still use the original buffer within the same budget.
    let (candidate, missing, dropped_bytes) = classify(&cells, na, live)?;
    #[cfg(test)]
    tests::phase(tests::Phase::Materializing);
    let column = match candidate {
        Candidate::Int { values, .. } => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, live)?;
            live.retain(1, BUFFER_OWNER_BYTES, "CSV integer buffer owner")?;
            Column::i64_with(values, valid)?
        }
        Candidate::Float(values) => {
            let values = values?;
            let present = || cells.iter().zip(&values).map(|(cell, &x)| {
                !token_is_missing(cell, na) && !mode.is_na(x)
            });
            let needs_mask = missing || (mode == FloatNaNMode::AsNA && present().any(|valid| !valid));
            let valid = input_validity(n, needs_mask, live, present())?;
            live.retain(1, BUFFER_OWNER_BYTES, "CSV float buffer owner")?;
            Column::f64_with(values, valid)?
        }
        Candidate::Pending => {
            let valid = token_validity(&cells, na, missing, live)?;
            let values = candidate_values(live, n, n, 0.0, "CSV float values")?;
            live.retain(1, BUFFER_OWNER_BYTES, "CSV float buffer owner")?;
            Column::f64_with(values, valid)?
        }
        Candidate::Bool(values) => {
            let values = values?;
            let valid = token_validity(&cells, na, missing, live)?;
            live.retain(1, BUFFER_OWNER_BYTES, "CSV boolean buffer owner")?;
            Column::bool_with(values, valid)?
        }
        Candidate::Text => {
            let valid = token_validity(&cells, na, missing, live)?;
            if dropped_bytes == 0 {
                return Column::from_str_buffer(cells, valid);
            }
            let payload = cells.buffers().1.len() - dropped_bytes;
            let bytes = (n as u128 + 1) * size_of::<i64>() as u128 + payload as u128 + 2 * BUFFER_OWNER_BYTES;
            live.retain(n, bytes, "CSV rewritten text")?;
            let mut rewritten = StrBufferBuilder::try_with_capacities(n, payload)?;
            for (i, cell) in cells.iter().enumerate() {
                rewritten.push(if valid.is_valid(i) { cell } else { "" });
            }
            Column::from_str_buffer(rewritten.finish(), valid)?
        }
    };
    drop(cells);
    live.release(raw_bytes)?;
    Ok(column)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use crate::read::{build_na_set, infer_column, ReadCsvOptions};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Phase {
        Classifying(usize),
        Materializing,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Numeric {
        Integer,
        Float,
    }

    struct Trace {
        phase: Phase,
        calls: Vec<(Phase, Numeric, String)>,
    }

    thread_local! {
        static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    }

    pub(super) fn phase(phase: Phase) {
        TRACE.with_borrow_mut(|trace| {
            if let Some(trace) = trace {
                trace.phase = phase;
            }
        });
    }

    pub(super) fn record(candidate: Numeric, token: &str) {
        TRACE.with_borrow_mut(|trace| {
            if let Some(trace) = trace {
                trace.calls.push((trace.phase, candidate, token.to_owned()));
            }
        });
    }

    #[test]
    fn winning_numeric_cells_are_not_reparsed() {
        use Numeric::{Float, Integer};
        use Phase::Classifying;

        let na = build_na_set(&ReadCsvOptions::default());
        for (cells, expected_dtype, expected_calls) in [
            (
                ["NA", "-9223372036854775808", "7", "-0"],
                volas_core::DType::I64,
                vec![(1, Integer, "-9223372036854775808"), (2, Integer, "7"), (3, Integer, "-0")],
            ),
            (
                ["-000", "NA", " 1e3 ", "18446744073709551616"],
                volas_core::DType::F64,
                vec![(0, Integer, "-000"), (2, Integer, "1e3"), (2, Float, "1e3"), (3, Float, "18446744073709551616")],
            ),
            (
                ["NA", "1.25", "+inf", "-0.0"],
                volas_core::DType::F64,
                vec![(1, Integer, "1.25"), (1, Float, "1.25"), (2, Float, "+inf"), (3, Float, "-0.0")],
            ),
        ] {
            TRACE.with(|trace| {
                assert!(trace.replace(Some(Trace { phase: Phase::Materializing, calls: Vec::new() })).is_none());
            });
            let column = infer_column(cells.into_iter().collect(), &na);
            let trace = TRACE.with(|trace| trace.take().unwrap());
            assert_eq!(column.unwrap().dtype(), expected_dtype);
            let calls = trace.calls.iter().map(|(phase, candidate, token)| (*phase, *candidate, token.as_str()));
            let expected = expected_calls.iter().map(|&(row, candidate, token)| (Classifying(row), candidate, token));
            assert!(calls.eq(expected), "{cells:?}: {:?}", trace.calls);
        }
    }
}
