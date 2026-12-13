//! Bounded observation-window continuation state for stateless `History::Window`
//! single-input directives (`median`, `minmax`, `rank`, `quantile`, `sem`, `dev`,
//! `mode`, `rci`, `skew`, `kurt`).
//!
//! Each carried state retains at most `period - 1` prior observations (under
//! `Clock::Observations`, skipping `NA` and, under `NanPolicy::Omit`, `NaN`) or
//! `period - 1` prior positional rows with a validity bitmask (under `Clock::Positions`).
//! Resuming over a suffix prepends those carried entries and runs the canonical batch
//! kernel, producing bit-identical results across arbitrarily long `NA` runs on bounded
//! frames.

use std::borrow::Cow;
use std::ops::Range;

use volas_compute::{decode_state_count, Clock, IndicatorOptions};
use volas_core::{Column, ColumnView, NanPolicy, Result, Validity, VolasError};

use crate::exec::operands::Operands;
use crate::exec_resume::BoundCommand;
use crate::operands::Frame;

use super::points::{FramedBatch, FramedPoints};

pub(crate) const OBS_WINDOW_NODE: f64 = -272.0;
const HEADER_WORDS: usize = 5;

pub(crate) fn is_obs_window(cmd: &BoundCommand<'_>) -> bool {
    matches!(
        (cmd.name, cmd.sub),
        (
            "median" | "rank" | "quantile" | "sem" | "dev" | "mode" | "rci" | "skew" | "kurt",
            None
        ) | ("minmax", Some("min" | "max"))
    )
}

pub(crate) fn period(cmd: &BoundCommand<'_>) -> usize {
    crate::exec::arg_usize(cmd.args, 0)
}

pub(crate) fn state_words(period: usize, options: IndicatorOptions) -> usize {
    let tail = period.saturating_sub(1);
    match options.window_clock {
        Clock::Observations => HEADER_WORDS.saturating_add(tail),
        Clock::Positions => HEADER_WORDS
            .saturating_add(tail)
            .saturating_add(tail.div_ceil(32)),
    }
}

pub(crate) fn work_bytes(cmd: &BoundCommand<'_>, options: IndicatorOptions, rows: usize) -> u128 {
    let effective_period = period(cmd).min(rows.saturating_add(1));
    let words = state_words(effective_period, options) as u128;
    let endpoints = 4 * (words * 16 + volas_compute::StateWords::OWNED_HEADER_BYTES);
    let combined = (rows as u128)
        .saturating_add(effective_period as u128)
        .saturating_mul(16);
    endpoints.saturating_add(combined)
}

fn effective_nan_policy(cmd: &BoundCommand<'_>, options: IndicatorOptions) -> NanPolicy {
    crate::exec::special::window_request(cmd.name, cmd.args, options)
        .map_or(options.nan_policy, volas_compute::window::WindowRequest::effective_nan_policy)
}

#[allow(clippy::ptr_arg)]
fn owned_bytes(input: &Cow<'_, Column>) -> u128 {
    match input {
        Cow::Owned(column) => column.storage_bytes(),
        Cow::Borrowed(_) => 0,
    }
}

fn read_exact_f64(col: &Column, row: usize) -> Result<Option<f64>> {
    if !col.is_valid(row) {
        return Ok(None);
    }
    match col.view() {
        ColumnView::F64(s, _) => Ok(Some(s[row])),
        ColumnView::F32(s, _) => Ok(Some(f64::from(s[row]))),
        ColumnView::I32(s, _) => Ok(Some(f64::from(s[row]))),
        ColumnView::Bool(s, _) => Ok(Some(if s[row] { 1.0 } else { 0.0 })),
        ColumnView::I64(s, _) => {
            let v = s[row];
            if v.unsigned_abs() > volas_core::numeric::F64_EXACT_INT {
                return Err(VolasError::PrecisionLoss(format!(
                    "int64 value {v} cannot be represented exactly as float64"
                )));
            }
            Ok(Some(v as f64))
        }
        _ => Err(VolasError::DType(format!(
            "directive operand must be a numeric column, got {}",
            col.dtype()
        ))),
    }
}

fn eval_column(
    frame: Frame<'_>,
    cmd: &BoundCommand<'_>,
    col: &Column,
    origin: usize,
) -> Result<Column> {
    let mut budget = frame.sub_budget(col.len())?;
    let options = frame.options();
    if let Some(request) = crate::exec::special::window_request(cmd.name, cmd.args, options) {
        return request.run_with_options(col, None, origin, options, &mut budget);
    }
    let p = period(cmd);
    match (cmd.name, cmd.sub) {
        ("minmax", Some("min")) => {
            volas_compute::indicators::llv_from(col, p, origin, options, &mut budget)
        }
        ("minmax", Some("max")) => {
            volas_compute::indicators::hhv_from(col, p, origin, options, &mut budget)
        }
        ("rci", None) => volas_compute::indicators::rci(col, p, origin, options, &mut budget),
        _ => unreachable!("checked obs_window command"),
    }
}

fn encode_from_column(
    frame: Frame<'_>,
    cmd: &BoundCommand<'_>,
    col: &Column,
    end: usize,
    since: usize,
    abs_end: usize,
) -> Result<Vec<f64>> {
    let p = period(cmd);
    let max_tail = p.saturating_sub(1).min(end);
    let options = frame.options();
    match options.window_clock {
        Clock::Observations => {
            let omit_nan = effective_nan_policy(cmd, options) == NanPolicy::Omit;
            let mut rev = frame.alloc::<f64>(max_tail, "obs window tail", 0)?;
            for row in (0..end).rev() {
                if rev.len() == max_tail {
                    break;
                }
                if let Some(v) = read_exact_f64(col, row)? {
                    if omit_nan && v.is_nan() {
                        continue;
                    }
                    rev.push(v);
                }
            }
            rev.reverse();
            let total = HEADER_WORDS + rev.len();
            let mut words = frame.alloc::<f64>(
                total,
                "obs window state",
                rev.capacity() as u128 * 8,
            )?;
            words.push(OBS_WINDOW_NODE);
            words.push(since as f64);
            words.push(abs_end as f64);
            words.push(p as f64);
            words.push(rev.len() as f64);
            words.extend_from_slice(&rev);
            Ok(words)
        }
        Clock::Positions => {
            let count = end.min(max_tail);
            let start = end - count;
            let mask_words = count.div_ceil(32);
            let total = HEADER_WORDS + count + mask_words;
            let mut words = frame.alloc::<f64>(total, "pos window state", 0)?;
            words.push(OBS_WINDOW_NODE);
            words.push(since as f64);
            words.push(abs_end as f64);
            words.push(p as f64);
            words.push(count as f64);
            for row in start..end {
                words.push(read_exact_f64(col, row)?.unwrap_or(0.0));
            }
            for w in 0..mask_words {
                let first = start + w * 32;
                let mut bits = 0u32;
                for row in first..end.min(first + 32) {
                    if col.is_valid(row) {
                        bits |= 1u32 << (row - first);
                    }
                }
                words.push(f64::from(bits));
            }
            Ok(words)
        }
    }
}

pub(crate) fn validate_words(
    cmd: &BoundCommand<'_>,
    options: IndicatorOptions,
    since: usize,
    end: usize,
    len: usize,
    word_at: &dyn Fn(usize) -> f64,
) -> Result<()> {
    let invalid = || VolasError::Value("invalid directive continuation state".into());
    if len < HEADER_WORDS || word_at(0) != OBS_WINDOW_NODE {
        return Err(invalid());
    }
    let p = period(cmd);
    let max_tail = p.saturating_sub(1).min(end);
    let s = decode_state_count(word_at(1)).ok_or_else(invalid)?;
    let e = decode_state_count(word_at(2)).ok_or_else(invalid)?;
    let sp = decode_state_count(word_at(3)).ok_or_else(invalid)?;
    let count = decode_state_count(word_at(4)).ok_or_else(invalid)?;
    if s != since || e != end || sp != p || count > max_tail || count > end.saturating_sub(since) {
        return Err(invalid());
    }
    match options.window_clock {
        Clock::Observations => {
            if len != HEADER_WORDS + count {
                return Err(invalid());
            }
            if effective_nan_policy(cmd, options) == NanPolicy::Omit {
                for i in 0..count {
                    if word_at(HEADER_WORDS + i).is_nan() {
                        return Err(invalid());
                    }
                }
            }
        }
        Clock::Positions => {
            let expected_count = end.saturating_sub(since).min(max_tail);
            let mask_words = count.div_ceil(32);
            if count != expected_count || len != HEADER_WORDS + count + mask_words {
                return Err(invalid());
            }
            for w in 0..mask_words {
                let raw = word_at(HEADER_WORDS + count + w);
                let Some(bits) = decode_state_count(raw) else {
                    return Err(invalid());
                };
                if bits > u32::MAX as usize {
                    return Err(invalid());
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn configured(
    cmd: &BoundCommand<'_>,
    words: &[f64],
    options: IndicatorOptions,
) -> bool {
    if words.len() < HEADER_WORDS || words[0] != OBS_WINDOW_NODE {
        return false;
    }
    let Some(since) = decode_state_count(words[1]) else {
        return false;
    };
    let Some(end) = decode_state_count(words[2]) else {
        return false;
    };
    validate_words(cmd, options, since, end, words.len(), &|i| words[i]).is_ok()
}

pub(crate) fn capture_endpoint(
    ops: &Operands<'_>,
    cmd: &BoundCommand<'_>,
) -> Result<Option<Vec<f64>>> {
    let input = ops.column(0, "close")?;
    let end = input.len();
    if end == 0 {
        return Ok(None);
    }
    let frame = ops.frame().with_resident(owned_bytes(&input));
    let origin = ops.origin();
    let abs_end = origin
        .checked_add(end)
        .ok_or_else(|| VolasError::Overflow("directive position overflow".into()))?;
    encode_from_column(frame, cmd, &input, end, origin, abs_end).map(Some)
}

#[allow(clippy::type_complexity)]
pub(in crate::exec_resume) fn capture_pass(
    ops: &Operands<'_>,
    cmd: &BoundCommand<'_>,
    marks: &[usize],
) -> Result<(Column, Option<Vec<f64>>, Option<Vec<f64>>, FramedBatch)> {
    let input = ops.column(0, "close")?;
    let frame = ops.frame().with_resident(owned_bytes(&input));
    let origin = ops.origin();
    let values = eval_column(frame, cmd, &input, origin)?;
    let height = input.len();
    let frame = frame.with_resident(values.allocated_bytes());
    let after = if height > 0 {
        let abs_end = origin
            .checked_add(height)
            .ok_or_else(|| VolasError::Overflow("directive position overflow".into()))?;
        Some(encode_from_column(frame, cmd, &input, height, origin, abs_end)?)
    } else {
        None
    };
    let before = if height > 1 {
        let abs_before = origin
            .checked_add(height - 1)
            .ok_or_else(|| VolasError::Overflow("directive position overflow".into()))?;
        let after_bytes = after.as_ref().map_or(0, |w| w.capacity() as u128 * 8);
        Some(encode_from_column(
            frame.with_resident(after_bytes),
            cmd,
            &input,
            height - 1,
            origin,
            abs_before,
        )?)
    } else {
        None
    };
    let valid_marks: Vec<usize> = marks
        .iter()
        .copied()
        .filter(|&m| m > 0 && m <= height)
        .collect();
    let batch = if valid_marks.is_empty() {
        FramedBatch::default()
    } else {
        let width = state_words(period(cmd).min(height.saturating_add(1)), frame.options());
        let mut points = FramedPoints::try_with_plan(
            valid_marks.len(),
            valid_marks.len().saturating_mul(width),
            frame.storage(),
        )?;
        for mark in valid_marks {
            let abs_mark = origin
                .checked_add(mark)
                .ok_or_else(|| VolasError::Overflow("directive position overflow".into()))?;
            let state = encode_from_column(
                frame.with_resident(points.allocated_bytes()),
                cmd,
                &input,
                mark,
                origin,
                abs_mark,
            )?;
            points.push(mark, &state)?;
        }
        points.finish_in(frame.storage())?
    };
    Ok((values, after, before, batch))
}

pub(crate) fn resume(
    frame: Frame<'_>,
    cmd: &BoundCommand<'_>,
    prev_state: &[f64],
    rows: Range<usize>,
    since: usize,
) -> Result<Option<(Column, Vec<f64>)>> {
    let options = frame.options();
    let prev_end = frame
        .origin()
        .checked_add(rows.start)
        .ok_or_else(|| VolasError::Overflow("directive position overflow".into()))?;
    if validate_words(cmd, options, since, prev_end, prev_state.len(), &|i| {
        prev_state[i]
    })
    .is_err()
    {
        return Ok(None);
    }
    if rows.is_empty() {
        let mut copy = frame.alloc::<f64>(prev_state.len(), "obs window state", 0)?;
        copy.extend_from_slice(prev_state);
        return Ok(Some((Column::f64(Vec::new()), copy)));
    }
    let count = decode_state_count(prev_state[4]).expect("validated count");
    let ops = Operands::rows(frame, cmd.series, rows.start, rows.end);
    let suffix = ops.column(0, "close")?;
    let total = count
        .checked_add(rows.len())
        .ok_or_else(|| VolasError::Overflow("directive window length overflow".into()))?;
    let suffix_bytes = owned_bytes(&suffix);
    let mut data = frame.alloc::<f64>(total, "obs window resume data", suffix_bytes)?;
    let mut valid_flags = frame.alloc::<bool>(
        total,
        "obs window resume validity",
        suffix_bytes + data.capacity() as u128 * 8,
    )?;
    match options.window_clock {
        Clock::Observations => {
            data.extend_from_slice(&prev_state[HEADER_WORDS..HEADER_WORDS + count]);
            valid_flags.resize(count, true);
        }
        Clock::Positions => {
            let mask_base = HEADER_WORDS + count;
            for i in 0..count {
                let word = decode_state_count(prev_state[mask_base + i / 32]).unwrap_or(0) as u32;
                let is_valid = (word & (1u32 << (i % 32))) != 0;
                data.push(if is_valid { prev_state[HEADER_WORDS + i] } else { 0.0 });
                valid_flags.push(is_valid);
            }
        }
    }
    for row in 0..rows.len() {
        match read_exact_f64(&suffix, row)? {
            Some(v) => {
                data.push(v);
                valid_flags.push(true);
            }
            None => {
                data.push(0.0);
                valid_flags.push(false);
            }
        }
    }
    let mask = Validity::from_valid_iter(total, valid_flags)?;
    let combined = Column::f64_with(data, mask)?;
    let eval_frame = frame.with_resident(suffix_bytes + combined.allocated_bytes());
    let out = eval_column(eval_frame, cmd, &combined, 0)?;
    let tail = out.slice(count, total)?;
    let abs_end = frame
        .origin()
        .checked_add(rows.end)
        .ok_or_else(|| VolasError::Overflow("directive position overflow".into()))?;
    let next_state = encode_from_column(
        frame.with_resident(
            suffix_bytes + combined.allocated_bytes() + tail.allocated_bytes(),
        ),
        cmd,
        &combined,
        total,
        since,
        abs_end,
    )?;
    Ok(Some((tail, next_state)))
}
