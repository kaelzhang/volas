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

/// Publish a contiguous batch kernel whose only allocation is the result Vec.
pub(crate) fn dense_batch_output(
    rows: usize, lookback: usize, budget: &mut MemoryBudget,
    calculate: impl FnOnce(&mut AdmittedPlan, PlanSlot) -> Result<Vec<f64>>,
) -> Result<Column> {
    try_dense_batch_output(rows, lookback, budget, |admitted, slot| {
        calculate(admitted, slot).map(Some)
    }).map(|column| column.expect("the batch calculation provides its output"))
}

/// Release the output reservation if a value-only kernel needs recovery.
pub(crate) fn try_dense_batch_output(
    rows: usize, lookback: usize, budget: &mut MemoryBudget,
    calculate: impl FnOnce(&mut AdmittedPlan, PlanSlot) -> Result<Option<Vec<f64>>>,
) -> Result<Option<Column>> {
    let kind = BufferKind::f64_with_missing_prefix(rows);
    let (plan, slot) = MaterializationPlan::single("contiguous indicator column bytes", rows, kind);
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let missing = lookback.min(rows);
    let mut values = if rows <= lookback {
        admitted.alloc_repeat(slot, 0.0, rows)?
    } else {
        let Some(values) = calculate(&mut admitted, slot)? else { return Ok(None); };
        values
    };
    values[..missing].fill(0.0);
    let column = admitted.publish_f64_with_missing_prefix(slot, values, missing)?;
    admitted.finish();
    scope.commit();
    Ok(Some(column))
}

/// Admit the kernel's total live storage and publish its final allocation in place.
/// `kernel_peak` includes the result payload. Only the excess over that payload is scratch.
pub(crate) fn dense_output(
    rows: usize, lookback: usize, kernel_peak: u128, budget: &mut MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<Vec<f64>>,
) -> Result<Column> {
    let role = "contiguous indicator column bytes";
    let result_kind = BufferKind::f64_with_missing_prefix(rows);
    let payload = result_kind.bytes();
    let owner = AdmittedWorkspace::owner_bytes();
    let scratch = if rows <= lookback { 0 } else { kernel_peak.saturating_sub(payload) };
    let mut plan = MaterializationPlan::new(role, rows);
    let slot = plan.push_workspace(payload, owner + scratch);
    let mut scope = budget.scope();
    let (admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, slot)?;
    let workspace = workspace.with_resident(owner);
    let (result_plan, result_slot) = MaterializationPlan::single(role, rows, result_kind);
    let mut result = result_plan.admit_in_workspace(workspace.clone(), 0)?;
    let missing = lookback.min(rows);
    let mut values = if rows <= lookback {
        result.alloc_repeat(result_slot, 0.0, rows)?
    } else {
        let values = calculate(&workspace)?;
        if values.len() != rows {
            return Err(VolasError::Value("incomplete contiguous indicator output".into()));
        }
        if values.capacity() == rows {
            result.claim_external(result_slot, payload);
            values
        } else {
            // A compact copy requires space for the first allocation until the copy is done.
            workspace.check(rows, values.capacity() as u128 * size_of::<f64>() as u128 + payload)?;
            let mut compact = result.alloc_vec(result_slot, rows)?;
            compact.extend(values);
            compact
        }
    };
    values[..missing].fill(0.0);
    let column = result.publish_f64_with_missing_prefix(result_slot, values, missing)?;
    result.finish();
    admitted.finish();
    scope.commit();
    Ok(column)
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
