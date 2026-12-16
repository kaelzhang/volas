//! Shared `IndicatorCodec` test helpers for migrating raw indicator tests onto the production resume path.

use crate::resume::StepOutcome;
use crate::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use volas_core::{Column, MemoryBudget, Result, VolasError};
use crate::IndicatorOptions;

pub(crate) fn workspace() -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("indicator codec test", 1 << 20);
    let scratch = plan.push_workspace(0, 16 << 20);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(scratch).unwrap();
    admitted.finish(); _s.commit();
    workspace
}

pub(crate) fn to_columns(inputs: &[&[f64]]) -> Vec<Column> {
    inputs.iter().map(|slice| Column::f64(slice.to_vec())).collect()
}

pub(crate) fn col_to_vec(col: &Column) -> Vec<f64> {
    (0..col.len()).map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN }).collect()
}

pub(crate) fn column_values_with(
    kernel: IndicatorKernel,
    options: IndicatorOptions,
    inputs: &[&[f64]],
    origin: usize,
) -> Result<Vec<f64>> {
    let codec = IndicatorCodec::new(kernel, options)?;
    let cols = to_columns(inputs);
    let refs: Vec<&Column> = cols.iter().collect();
    let out = codec.column(&refs, origin, &mut MemoryBudget::host_default())?;
    Ok(col_to_vec(&out))
}

pub(crate) fn column_values(kernel: IndicatorKernel, inputs: &[&[f64]], origin: usize) -> Result<Vec<f64>> {
    column_values_with(kernel, IndicatorOptions::default(), inputs, origin)
}

pub(crate) fn capture_words_with(
    kernel: IndicatorKernel,
    options: IndicatorOptions,
    inputs: &[&[f64]],
    origin: usize,
) -> Result<Vec<f64>> {
    let codec = IndicatorCodec::new(kernel, options)?;
    let cols = to_columns(inputs);
    let refs: Vec<&Column> = cols.iter().collect();
    let len = inputs.first().map_or(0, |s| s.len());
    let ws = workspace();
    let state = codec.capture(&refs, origin, 0..len, &ws)?;
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words)?;
    Ok(words)
}

pub(crate) fn capture_words(kernel: IndicatorKernel, inputs: &[&[f64]], origin: usize) -> Result<Vec<f64>> {
    capture_words_with(kernel, IndicatorOptions::default(), inputs, origin)
}

pub(crate) fn resume_batch_with(
    kernel: IndicatorKernel,
    options: IndicatorOptions,
    inputs: &[&[f64]],
    origin: usize,
    from: usize,
    state_words: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let codec = IndicatorCodec::new(kernel, options)?;
    let len = inputs.first().map_or(0, |s| s.len());
    if inputs.iter().any(|s| s.len() != len) {
        return Err(VolasError::Shape("unequal input lengths".into()));
    }
    if from > len {
        return Err(VolasError::Value("resume start past input end".into()));
    }
    let ws = workspace();
    let mut state = codec.restore(state_words, &ws)?;
    let clock = codec.clock();
    let mut values = Vec::with_capacity(len - from);
    let mut row_vals = vec![None; inputs.len()];
    for row in from..len {
        for (dst, src) in row_vals.iter_mut().zip(inputs) {
            *dst = Some(src[row]);
        }
        match codec.advance_row(&mut state, origin + row, &row_vals, clock, &ws)? {
            StepOutcome::Value(v) => values.push(v.unwrap_or(f64::NAN)),
            StepOutcome::RescaleDeclined => {
                return Err(VolasError::Value("safe rescale not applicable".into()));
            }
        }
    }
    let mut next_words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut next_words)?;
    Ok((values, next_words))
}

pub(crate) fn resume_batch(
    kernel: IndicatorKernel,
    inputs: &[&[f64]],
    origin: usize,
    from: usize,
    state_words: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    resume_batch_with(kernel, IndicatorOptions::default(), inputs, origin, from, state_words)
}

pub(crate) fn resume_one_with(
    kernel: IndicatorKernel,
    options: IndicatorOptions,
    inputs: &[&[f64]],
    origin: usize,
    row: usize,
    state_words: &[f64],
) -> Result<(f64, Vec<f64>)> {
    let codec = IndicatorCodec::new(kernel, options)?;
    let len = inputs.first().map_or(0, |s| s.len());
    if inputs.iter().any(|s| s.len() != len) || row >= len {
        return Err(VolasError::Shape("row out of input range".into()));
    }
    let ws = workspace();
    let mut state = codec.restore(state_words, &ws)?;
    let clock = codec.clock();
    let row_vals: Vec<Option<f64>> = inputs.iter().map(|s| Some(s[row])).collect();
    let out = match codec.advance_row(&mut state, origin + row, &row_vals, clock, &ws)? {
        StepOutcome::Value(v) => v.unwrap_or(f64::NAN),
        StepOutcome::RescaleDeclined => {
            return Err(VolasError::Value("safe rescale not applicable".into()));
        }
    };
    let mut next_words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut next_words)?;
    Ok((out, next_words))
}

pub(crate) fn resume_one(
    kernel: IndicatorKernel,
    inputs: &[&[f64]],
    origin: usize,
    row: usize,
    state_words: &[f64],
) -> Result<(f64, Vec<f64>)> {
    resume_one_with(kernel, IndicatorOptions::default(), inputs, origin, row, state_words)
}
