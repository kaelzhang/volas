//! Storage and row mapping for typed indicator entry points.

use volas_core::materialization::{AdmittedWorkspace, BudgetScope};
use volas_core::{AdmittedValidityBuilder, Column, MemoryBudget, Result};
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
    calculate: impl FnOnce(&ObservationPlan, &AdmittedWorkspace, &mut BudgetScope<'_>) -> Result<T>,
) -> Result<T> {
    run_with_validation(inputs, origin, clock, options, true, budget, calculate)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_validation<T>(
    inputs: &[&Column],
    origin: usize,
    clock: KernelClock,
    options: IndicatorOptions,
    validate_rows: bool,
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &AdmittedWorkspace, &mut BudgetScope<'_>) -> Result<T>,
) -> Result<T> {
    let len = inputs.first().map_or(0, |input| input.len());
    let range = 0..len;
    if validate_rows {
        validate_inputs_at(inputs, &range, origin, clock, options.nan_policy)?;
    }
    let mut scope = budget.scope();
    let workspace = scope.workspace("indicator column bytes");
    let observations = ObservationPlan::classify(range, &workspace, |row| classify_row(inputs, row, options.nan_policy))?;
    let result = calculate(&observations, &workspace, &mut scope)?;
    scope.commit();
    Ok(result)
}

pub(crate) fn admit<T>(
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<T>,
) -> Result<T> {
    let scope = budget.scope();
    let workspace = scope.workspace("indicator column bytes");
    let result = calculate(&workspace)?;
    scope.commit();
    Ok(result)
}

pub(crate) fn output(
    workspace: &AdmittedWorkspace,
    len: usize,
    result: impl IntoIterator<Item = Option<f64>>,
) -> Result<Column> {
    let mut values = workspace.vec(len)?;
    let mut validity = AdmittedValidityBuilder::new(len, workspace)?;
    for value in result {
        values.try_push(value.unwrap_or_default(), workspace)?;
        validity.push(value.is_some())?;
    }
    let validity = validity.finish()?;
    f64_column_from_admitted(values, validity, workspace)
}

pub(crate) fn pointwise<const N: usize>(
    inputs: [&Column; N],
    origin: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    evaluate: impl Fn([f64; N]) -> f64,
) -> Result<Column> {
    let len = inputs[0].len();
    run(&inputs, origin, KernelClock::Pointwise, options, budget, |rows, workspace, _| {
        output(workspace, len, (0..len).map(|row| match rows.row(row) {
            crate::missing::KernelRow::Gap => None,
            crate::missing::KernelRow::NaN => Some(f64::NAN),
            crate::missing::KernelRow::Value => Some(evaluate(inputs.map(|input| input.get_f64(row)))),
        }))
    })
}
