//! Storage and row mapping for typed indicator entry points.

use volas_core::materialization::{AdmittedVec, AdmittedWorkspace, BudgetScope};
use volas_core::{Buffer, Column, MemoryBudget, Result, Validity, VolasError};
use crate::IndicatorOptions;

use crate::missing::{KernelClock, KernelRow, ObservationPlan, classify_row, validate_inputs_at};

pub(crate) mod average;
pub(crate) mod batch;
pub(crate) mod directional;
pub(crate) mod gain_loss;
pub(crate) mod hilbert;
pub(crate) mod row_input;
pub(crate) mod technical;
pub(crate) mod volatility_channel;
pub(crate) mod volume;

/// Funded validity bitmap builder backed by `AdmittedVec<u64>`.
pub(crate) struct AdmittedValidity {
    words: AdmittedVec<u64>,
    len: usize,
    all_valid: bool,
}

impl AdmittedValidity {
    pub(crate) fn new(len: usize, workspace: &AdmittedWorkspace) -> Result<Self> {
        let word_count = len.div_ceil(64);
        let mut words = workspace.vec(word_count)?;
        for _ in 0..word_count {
            words.try_push(0, workspace)?;
        }
        Ok(Self { words, len: 0, all_valid: true })
    }

    #[inline]
    pub(crate) fn push(&mut self, valid: bool) {
        let idx = self.len;
        if valid {
            self.words.as_mut_slice()[idx / 64] |= 1u64 << (idx % 64);
        } else {
            self.all_valid = false;
        }
        self.len = idx + 1;
    }

    pub(crate) fn finish(self, workspace: &AdmittedWorkspace) -> Result<Validity> {
        if self.all_valid {
            Ok(Validity::dense())
        } else {
            Validity::from_admitted_words(self.words, self.len, workspace)
        }
    }
}

pub(crate) fn missing_prefix_validity(
    len: usize,
    missing: usize,
    _workspace: &AdmittedWorkspace,
) -> Result<Validity> {
    Ok(Validity::missing_prefix(len, missing))
}

pub(crate) fn f64_column_from_admitted(
    values: AdmittedVec<f64>,
    validity: Validity,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let buffer = Buffer::from_admitted(values, workspace)?;
    Column::from_f64_buffer(buffer, validity)
}

pub(crate) fn bool_column_from_admitted(
    values: AdmittedVec<bool>,
    validity: Validity,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let buffer = Buffer::from_admitted(values, workspace)?;
    Column::from_bool_buffer(buffer, validity)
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
    if input.as_f64().is_none() { input.len() as u128 * size_of::<f64>() as u128 } else { 0 }
}

pub(crate) fn contiguous_inputs_bytes(inputs: &[&Column]) -> u128 {
    inputs.iter().map(|input| contiguous_input_bytes(input)).sum()
}

fn stage_into<'a>(
    inputs: &[&'a Column],
    staged: &mut [std::borrow::Cow<'a, [f64]>],
    workspace: &AdmittedWorkspace,
) -> Result<u128> {
    let mut live = 0u128;
    for (destination, input) in staged.iter_mut().zip(inputs) {
        *destination = contiguous_input(input, workspace, live)?;
        live += contiguous_input_bytes(input);
    }
    Ok(live)
}

pub(crate) fn stage_contiguous_inputs<'a, const N: usize>(
    inputs: [&'a Column; N],
    workspace: &AdmittedWorkspace,
) -> Result<([std::borrow::Cow<'a, [f64]>; N], u128)> {
    let mut staged: [std::borrow::Cow<'a, [f64]>; N] =
        std::array::from_fn(|_| std::borrow::Cow::Borrowed(&[] as &[f64]));
    let live = stage_into(&inputs, &mut staged, workspace)?;
    Ok((staged, live))
}

pub(crate) fn stage_contiguous_slice<'a>(
    inputs: &[&'a Column],
    workspace: &AdmittedWorkspace,
) -> Result<([std::borrow::Cow<'a, [f64]>; 8], u128)> {
    let mut staged: [std::borrow::Cow<'a, [f64]>; 8] =
        std::array::from_fn(|_| std::borrow::Cow::Borrowed(&[] as &[f64]));
    let live = stage_into(inputs, &mut staged, workspace)?;
    Ok((staged, live))
}

/// Publish a contiguous batch kernel whose only allocation is the result Vec.
pub(crate) fn dense_batch_output(
    rows: usize, lookback: usize, budget: &mut MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<AdmittedVec<f64>>,
) -> Result<Column> {
    try_dense_batch_output(rows, lookback, budget, |workspace| {
        calculate(workspace).map(Some)
    }).map(|column| column.expect("the batch calculation provides its output"))
}

/// Release the output reservation if a value-only kernel needs recovery.
pub(crate) fn try_dense_batch_output(
    rows: usize, lookback: usize, budget: &mut MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<Option<AdmittedVec<f64>>>,
) -> Result<Option<Column>> {
    let scope = budget.scope();
    let workspace = scope.workspace("contiguous indicator column bytes");
    let missing = lookback.min(rows);
    let mut values = if rows <= lookback {
        let mut v = workspace.vec(rows)?;
        for _ in 0..rows {
            v.try_push(0.0, &workspace)?;
        }
        v
    } else {
        let Some(values) = calculate(&workspace)? else { return Ok(None); };
        if values.len() != rows {
            return Err(VolasError::Value("incomplete contiguous indicator output".into()));
        }
        values
    };
    values.as_mut_slice()[..missing].fill(0.0);
    let validity = missing_prefix_validity(rows, missing, &workspace)?;
    let column = f64_column_from_admitted(values, validity, &workspace)?;
    scope.commit();
    Ok(Some(column))
}

/// Admit the kernel's total live storage and publish its final allocation in place.
pub(crate) fn dense_output(
    rows: usize, lookback: usize, _kernel_peak: u128, budget: &mut MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<Vec<f64>>,
) -> Result<Column> {
    let mut scope = budget.scope();
    let workspace = scope.workspace("contiguous indicator column bytes");
    let missing = lookback.min(rows);
    let validity = Validity::missing_prefix(rows, missing);
    let column = if rows <= lookback {
        let mut v = workspace.vec(rows)?;
        for _ in 0..rows {
            v.try_push(0.0, &workspace)?;
        }
        f64_column_from_admitted(v, validity, &workspace)?
    } else {
        let mut raw = calculate(&workspace)?;
        if raw.len() != rows {
            return Err(VolasError::Value("incomplete contiguous indicator output".into()));
        }
        raw[..missing].fill(0.0);
        let col = Column::from_f64_buffer(Buffer::from(raw), validity)?;
        col.admit_storage_in(&mut scope)?;
        col
    };
    scope.commit();
    Ok(column)
}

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
    let mut validity = AdmittedValidity::new(len, workspace)?;
    for value in result {
        values.try_push(value.unwrap_or_default(), workspace)?;
        validity.push(value.is_some());
    }
    let validity = validity.finish(workspace)?;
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
            KernelRow::Gap => None,
            KernelRow::NaN => Some(f64::NAN),
            KernelRow::Value => Some(evaluate(inputs.map(|input| input.get_f64(row)))),
        }))
    })
}
