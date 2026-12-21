//! Storage and row mapping for typed indicator entry points.

use volas_core::materialization::AllocSink;
use volas_core::{Column, MemoryBudget, Result};
use crate::IndicatorOptions;

pub(crate) use crate::buf::f64_column_from_admitted;
use crate::missing::{KernelClock, ObservationPlan, classify_row, validate_inputs_at};

pub(crate) mod average;
pub(crate) mod batch;
pub(crate) mod technical;

pub(crate) fn run<T>(
    inputs: &[&Column],
    origin: usize,
    clock: KernelClock,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &mut AllocSink<'_, '_>) -> Result<T>,
) -> Result<T> {
    run_with_validation(inputs, origin, clock, options, true, budget, calculate)
}

pub(crate) fn run_scoped<T>(
    inputs: &[&Column],
    origin: usize,
    clock: KernelClock,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &mut volas_core::materialization::BudgetScope<'_>) -> Result<T>,
) -> Result<T> {
    let len = inputs.first().map_or(0, |input| input.len());
    let range = 0..len;
    validate_inputs_at(inputs, &range, origin, clock, options.nan_policy)?;
    let mut scope = budget.scope();
    let observations = {
        let mut sink = scope.sink("indicator column bytes");
        ObservationPlan::classify(range, &mut sink, |row| classify_row(inputs, row, options.nan_policy))?
    };
    let result = calculate(&observations, &mut scope)?;
    scope.commit();
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_validation<T>(
    inputs: &[&Column],
    origin: usize,
    clock: KernelClock,
    options: IndicatorOptions,
    validate_rows: bool,
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &mut AllocSink<'_, '_>) -> Result<T>,
) -> Result<T> {
    let len = inputs.first().map_or(0, |input| input.len());
    let range = 0..len;
    if validate_rows {
        validate_inputs_at(inputs, &range, origin, clock, options.nan_policy)?;
    }
    let mut scope = budget.scope();
    let mut sink = scope.sink("indicator column bytes");
    let observations = ObservationPlan::classify(range, &mut sink, |row| classify_row(inputs, row, options.nan_policy))?;
    let result = calculate(&observations, &mut sink)?;
    drop(sink);
    scope.commit();
    Ok(result)
}

pub(crate) fn admit<T>(
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&mut AllocSink<'_, '_>) -> Result<T>,
) -> Result<T> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("indicator column bytes");
    let result = calculate(&mut sink)?;
    drop(sink);
    scope.commit();
    Ok(result)
}

pub(crate) fn output(
    sink: &mut AllocSink<'_, '_>,
    len: usize,
    result: impl IntoIterator<Item = Option<f64>>,
) -> Result<Column> {
    let mut values = sink.vec(len)?;
    let mut saw_valid = false;
    let mut prefix_missing = 0usize;
    let mut words: Option<volas_core::materialization::AdmittedVec<u64>> = None;
    for (row, value) in result.into_iter().enumerate() {
        let valid = value.is_some();
        values.try_push(value.unwrap_or_default(), sink)?;
        if let Some(bits) = &mut words {
            if valid {
                bits.as_mut_slice()[row / 64] |= 1u64 << (row % 64);
            }
        } else if valid {
            saw_valid = true;
        } else if !saw_valid {
            prefix_missing += 1;
        } else {
            let word_count = len.div_ceil(64);
            let mut bits = sink.with_role("validity words").vec::<u64>(word_count)?;
            for _ in 0..word_count {
                bits.try_push(0u64, &mut sink.with_role("validity words"))?;
            }
            for prev in prefix_missing..row {
                bits.as_mut_slice()[prev / 64] |= 1u64 << (prev % 64);
            }
            words = Some(bits);
        }
    }
    let validity = if let Some(bits) = words {
        volas_core::Validity::from_admitted_words(bits, len, sink)?
    } else if prefix_missing == 0 {
        volas_core::Validity::dense()
    } else {
        volas_core::Validity::missing_prefix(len, prefix_missing)
    };
    f64_column_from_admitted(values, validity, sink)
}

pub(crate) fn pointwise<const N: usize>(
    inputs: [&Column; N],
    origin: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    evaluate: impl Fn([f64; N]) -> f64,
) -> Result<Column> {
    let len = inputs[0].len();
    run(&inputs, origin, KernelClock::Pointwise, options, budget, |rows, sink| {
        output(sink, len, (0..len).map(|row| match rows.row(row) {
            crate::missing::KernelRow::Gap => None,
            crate::missing::KernelRow::NaN => Some(f64::NAN),
            crate::missing::KernelRow::Value => Some(evaluate(inputs.map(|input| input.get_f64(row)))),
        }))
    })
}
