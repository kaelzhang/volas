//! Storage and row mapping for typed indicator entry points.

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{
    AdmittedPlan, BufferKind, Column, DType, IndicatorOptions, MaterializationPlan, MemoryBudget,
    PlanSlot, Result, ValiditySpec, VolasError,
};

use crate::missing::{KernelClock, KernelRow, ObservationPlan, classify_row, validate_inputs};

pub(crate) mod average;
pub(crate) mod batch;
pub(crate) mod technical;

/// Borrow an uninterrupted finite float64 input without inspecting each row.
pub(crate) fn is_dense_float(input: &Column) -> bool {
    input.dtype().is_float() && !input.validity().has_nulls()
        && input.input_fact() <= volas_core::missing::InputFact::Finite
}

pub(crate) fn dense_f64(input: &Column) -> Option<&[f64]> {
    is_dense_float(input).then(|| input.as_f64()).flatten()
}

pub(crate) fn contiguous_input<'a>(
    input: &'a Column, workspace: &AdmittedWorkspace, live: u128,
) -> Result<std::borrow::Cow<'a, [f64]>> {
    if let Some(data) = input.as_f64() { return Ok(std::borrow::Cow::Borrowed(data)); }
    let mut data = workspace.alloc_vec(input.len(), live)?;
    data.extend((0..input.len()).map(|row| input.get_f64(row)));
    Ok(std::borrow::Cow::Owned(data))
}

pub(crate) fn contiguous_input_bytes(input: &Column) -> u128 {
    if input.dtype() == DType::F32 { input.len() as u128 * size_of::<f64>() as u128 } else { 0 }
}

pub(crate) fn dense_output(
    rows: usize, lookback: usize, scratch: u128, budget: &mut MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<Vec<f64>>,
) -> Result<Column> {
    admit(rows, 1, scratch, budget, |workspace, admitted, slot| {
        if rows <= lookback {
            return output(admitted, slot, rows, std::iter::repeat_n(None, rows));
        }
        let mut values = calculate(workspace)?;
        if values.len() != rows {
            return Err(VolasError::Value("incomplete contiguous indicator output".into()));
        }
        if values.capacity() != rows {
            return output(admitted, slot, rows, values.into_iter().enumerate().map(|(row, value)| {
                (row >= lookback).then_some(value)
            }));
        }
        admitted.claim_external(slot, rows as u128 * size_of::<f64>() as u128);
        values[..lookback].fill(0.0);
        let validity = admitted.alloc_validity_with_missing_prefix(slot, rows, lookback)?;
        Column::f64_with(values, validity)
    })
}

pub(crate) fn period(value: usize) -> Result<()> {
    if value == 0 {
        return Err(VolasError::Value("period must be positive".into()));
    }
    Ok(())
}

pub(crate) fn run<T>(
    inputs: &[&Column],
    clock: KernelClock,
    options: IndicatorOptions,
    output_count: usize,
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&ObservationPlan, &AdmittedWorkspace, &mut AdmittedPlan, PlanSlot) -> Result<T>,
) -> Result<T> {
    let len = inputs.first().map_or(0, |input| input.len());
    let range = 0..len;
    validate_inputs(inputs, &range, clock, options.nan_policy)?;
    admit(len, output_count, ObservationPlan::scratch_bytes(len), budget, |workspace, admitted, first| {
        let observations = ObservationPlan::classify(range, workspace, |row| classify_row(inputs, row, options.nan_policy))?;
        let workspace = workspace.with_resident(observations.allocated_bytes());
        calculate(&observations, &workspace, admitted, first)
    })
}

pub(crate) fn admit<T>(
    len: usize,
    output_count: usize,
    scratch_bytes: u128,
    budget: &mut MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace, &mut AdmittedPlan, PlanSlot) -> Result<T>,
) -> Result<T> {
    let role = "indicator column bytes";
    let bookkeeping = (32 + 8 * output_count as u128) * size_of::<usize>() as u128;
    let output = BufferKind::FixedColumn {
        dtype: DType::F64,
        rows: len,
        spare: 0,
        validity: ValiditySpec::Bitmap { rows: len },
    };
    let mut plan = MaterializationPlan::new(role, len);
    let first = plan.next_slot();
    for _ in 0..output_count {
        plan.push(output, volas_core::SharingMode::Owned, volas_core::Lifetime::Persistent);
    }
    let scratch = plan.push_workspace(bookkeeping, scratch_bytes);
    let mut scope = budget.scope();
    let (mut admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, scratch)?;
    let workspace = workspace.with_resident(bookkeeping);
    let result = calculate(&workspace, &mut admitted, first)?;
    admitted.finish();
    scope.commit();
    Ok(result)
}

pub(crate) fn output(
    admitted: &mut AdmittedPlan,
    slot: PlanSlot,
    len: usize,
    result: impl IntoIterator<Item = Option<f64>>,
) -> Result<Column> {
    let mut values = admitted.alloc_vec(slot, len)?;
    let mut validity = admitted.alloc_validity_builder(slot, len)?;
    for value in result {
        values.push(value.unwrap_or_default());
        validity.extend([value.is_some()]);
    }
    Column::f64_with(values, validity.finish())
}

pub(crate) fn pointwise<const N: usize>(
    inputs: [&Column; N],
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    evaluate: impl Fn([f64; N]) -> f64,
) -> Result<Column> {
    let len = inputs[0].len();
    run(&inputs, KernelClock::Pointwise, options, 1, budget, |rows, _, admitted, slot| {
        output(admitted, slot, len, (0..len).map(|row| match rows.row(row) {
            KernelRow::Gap => None,
            KernelRow::NaN => Some(f64::NAN),
            KernelRow::Value => Some(evaluate(inputs.map(|input| input.get_f64(row)))),
        }))
    })
}
