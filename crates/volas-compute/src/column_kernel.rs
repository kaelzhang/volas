//! Storage and row mapping for typed indicator entry points.

use volas_core::budget::{
    try_alloc_exact_vec, FundedValidityBuilder, MemoryBudget, MemoryReservation,
};
use volas_core::{Column, Result};
use crate::IndicatorOptions;

pub(crate) use crate::buf::f64_column_from_vec;
use crate::missing::{KernelClock, ObservationPlan, classify_row, validate_inputs_at};

pub(crate) mod average;
pub(crate) mod batch;
pub(crate) mod technical;

pub(crate) fn run<T>(
    inputs: &[&Column],
    origin: usize,
    clock: KernelClock,
    options: IndicatorOptions,
    budget: &MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &mut MemoryReservation) -> Result<T>,
) -> Result<T> {
    run_with_validation(inputs, origin, clock, options, true, budget, calculate)
}

pub(crate) fn run_budgeted<T>(
    inputs: &[&Column],
    origin: usize,
    clock: KernelClock,
    options: IndicatorOptions,
    budget: &MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &mut MemoryReservation, &MemoryBudget) -> Result<T>,
) -> Result<T> {
    let len = inputs.first().map_or(0, |input| input.len());
    let range = 0..len;
    validate_inputs_at(inputs, &range, origin, clock, options.nan_policy)?;
    let mut res = budget.try_reserve(0, "indicator column bytes")?;
    let observations =
        ObservationPlan::classify(range, &mut res, |row| classify_row(inputs, row, options.nan_policy))?;
    let result = calculate(&observations, &mut res, budget)?;
    observations.drop_in(&mut res);
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_validation<T>(
    inputs: &[&Column],
    origin: usize,
    clock: KernelClock,
    options: IndicatorOptions,
    validate_rows: bool,
    budget: &MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &mut MemoryReservation) -> Result<T>,
) -> Result<T> {
    let len = inputs.first().map_or(0, |input| input.len());
    let range = 0..len;
    if validate_rows {
        validate_inputs_at(inputs, &range, origin, clock, options.nan_policy)?;
    }
    let mut res = budget.try_reserve(0, "indicator column bytes")?;
    let observations =
        ObservationPlan::classify(range, &mut res, |row| classify_row(inputs, row, options.nan_policy))?;
    let result = calculate(&observations, &mut res)?;
    observations.drop_in(&mut res);
    Ok(result)
}

pub(crate) fn admit<T>(
    budget: &MemoryBudget,
    calculate: impl FnOnce(&mut MemoryReservation) -> Result<T>,
) -> Result<T> {
    let mut res = budget.try_reserve(0, "indicator column bytes")?;
    calculate(&mut res)
}

pub(crate) fn output(
    res: &mut MemoryReservation,
    len: usize,
    result: impl IntoIterator<Item = Option<f64>>,
) -> Result<Column> {
    let role = "indicator column bytes";
    let mut values = try_alloc_exact_vec::<f64>(len, res, role)?;
    let validity = match (|| {
        let mut vb = FundedValidityBuilder::new(len, res);
        for value in result {
            values.push(value.unwrap_or_default());
            vb.push(value.is_some())?;
        }
        vb.finish()
    })() {
        Ok(validity) => validity,
        Err(err) => {
            crate::buf::drop_vec(values, res);
            return Err(err);
        }
    };
    f64_column_from_vec(values, validity, res, role)
}

pub(crate) fn pointwise<const N: usize>(
    inputs: [&Column; N],
    origin: usize,
    options: IndicatorOptions,
    budget: &MemoryBudget,
    evaluate: impl Fn([f64; N]) -> f64,
) -> Result<Column> {
    let len = inputs[0].len();
    run(&inputs, origin, KernelClock::Pointwise, options, budget, |rows, res| {
        output(res, len, (0..len).map(|row| match rows.row(row) {
            crate::missing::KernelRow::Gap => None,
            crate::missing::KernelRow::NaN => Some(f64::NAN),
            crate::missing::KernelRow::Value => Some(evaluate(inputs.map(|input| input.get_f64(row)))),
        }))
    })
}
