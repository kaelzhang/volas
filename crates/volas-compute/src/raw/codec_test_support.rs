//! Shared `IndicatorCodec` test helpers for migrating raw indicator tests onto the production resume path.

use crate::{IndicatorCodec, IndicatorInput, IndicatorKernel};
use volas_core::budget::MemoryReservation;
use volas_core::{Column, PhysicalRow, Result, VolasError};
use crate::IndicatorOptions;

pub(crate) fn with_sink<R>(f: impl FnOnce(&mut MemoryReservation) -> R) -> R {
    let budget = volas_core::test_support::ar7_tracked_budget();
    let mut res = budget.try_reserve(0, "indicator codec test").unwrap();
    f(&mut res)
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
    let out = codec.column(&refs, PhysicalRow(origin), &mut volas_core::test_support::ar7_tracked_budget())?;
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
    let state = with_sink(|ws| codec.capture(&refs, origin, 0..len, ws))?;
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
    let cols = to_columns(inputs);
    let refs: Vec<&Column> = cols.iter().collect();
    with_sink(|ws| {
        let mut state = codec.restore(state_words, ws)?;
        let mut values = Vec::with_capacity(len - from);
        for row in from..len {
            let step = codec.step(
                &mut state,
                IndicatorInput { columns: &refs, origin: PhysicalRow(origin) },
                PhysicalRow(origin + row),
                ws,
            )?;
            values.push(match step {
                crate::IndicatorStep::Value(volas_core::Scalar::F64(v)) => v,
                crate::IndicatorStep::Value(volas_core::Scalar::NA(_)) => f64::NAN,
                other => panic!("unexpected indicator step: {other:?}"),
            });
        }
        let mut next_words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut next_words)?;
        Ok((values, next_words))
    })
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
    let cols = to_columns(inputs);
    let refs: Vec<&Column> = cols.iter().collect();
    with_sink(|ws| {
        let mut state = codec.restore(state_words, ws)?;
        let out = match codec.step(
            &mut state,
            IndicatorInput { columns: &refs, origin: PhysicalRow(origin) },
            PhysicalRow(origin + row),
            ws,
        )? {
            crate::IndicatorStep::Value(volas_core::Scalar::F64(v)) => v,
            crate::IndicatorStep::Value(volas_core::Scalar::NA(_)) => f64::NAN,
            other => panic!("unexpected indicator step: {other:?}"),
        };
        let mut next_words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut next_words)?;
        Ok((out, next_words))
    })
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
