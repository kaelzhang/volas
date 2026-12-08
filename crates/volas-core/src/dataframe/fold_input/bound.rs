//! Budgeted branches of an open-period reduction.
use super::*;
use crate::column::fold::{ColumnFold, FoldCellValue, FoldValue};
use crate::dataframe::admit_prepare::FoldTargetPlan;
use crate::Scalar;

type FoldState = ColumnFold<Arc<str>>;
type FoldBranch = Arc<Vec<FoldState>>;

/// The full current reduction and the state immediately before the latest bar.
/// Cloning shares immutable branches. A candidate only copies the selected branch.
#[derive(Clone)]
pub struct CheckpointFold {
    source: Arc<Vec<SourceColumn>>,
    options: ReductionOptions,
    current: FoldBranch,
    previous: Option<FoldBranch>,
}

impl FoldLayout {
    /// Build both branches from admitted raw positions in their input order.
    pub fn seed_checkpoint(
        &self,
        rows: &DataFrame,
        positions: &[usize],
        budget: &mut MemoryBudget,
    ) -> Result<CheckpointFold> {
        self.check_schema(rows, false)?;
        if !rows.computed.is_empty() || positions.iter().any(|&row| row >= rows.height) {
            return Err(schema_error());
        }
        let (&last, prefix) = positions.split_last().ok_or_else(schema_error)?;
        let mut budget = budget.scope();
        let mut current = reserve_branch(self.source.len(), &mut budget)?;
        let mut previous = if prefix.is_empty() {
            None
        } else {
            Some(reserve_branch(self.source.len(), &mut budget)?)
        };
        for (source, col) in self.source.iter().zip(&rows.columns) {
            let mut state = ColumnFold::new(source.dtype, source.op, self.options, &mut budget)?;
            for &row in prefix {
                state.push(observation(col, row, source.op), &mut budget, |text, _| Ok(text))?;
            }
            let mut state = state.try_map_text(|text| retain_text(text, &mut budget))?;
            if let Some(previous) = &mut previous {
                let mut scratch = budget.scope();
                previous.push(state.try_clone_in(&mut scratch)?);
            }
            state.push(observation(col, last, source.op), &mut budget, retain_text)?;
            current.push(state);
        }
        budget.commit();
        Ok(CheckpointFold {
            source: self.source.clone(),
            options: self.options,
            current: Arc::new(current),
            previous: previous.map(Arc::new),
        })
    }
}

impl CheckpointFold {
    pub fn reduction_options(&self) -> ReductionOptions { self.options }

    pub fn has_previous(&self) -> bool { self.previous.is_some() }

    /// Check the admitted bar's raw schema and effective aggregation identity.
    pub fn check_bar(&self, bar: &AdmittedBar<'_, '_>) -> Result<()> {
        if !Arc::ptr_eq(&self.source, &bar.layout.source) {
            if self.source.len() != bar.layout.source.len() {
                return Err(schema_error());
            }
            for (expected, incoming) in self.source.iter().zip(bar.layout.source.iter()) {
                if expected.name != incoming.name {
                    return Err(schema_error());
                }
                if expected.dtype != incoming.dtype {
                    return Err(VolasError::DType(format!("fold raw dtype differs for {:?}", expected.name)));
                }
                if expected.op != incoming.op {
                    return Err(spec_error());
                }
            }
        }
        if self.options != bar.layout.options {
            return Err(spec_error());
        }
        Ok(())
    }

    /// Admit an independently supplied bar against the raw schema.
    pub fn admit_raw<'a>(&self, raw: &'a DataFrame) -> Result<Cow<'a, DataFrame>> {
        let exact = raw.computed.is_empty() && raw.width() == self.source.len()
            && raw.names.iter().zip(&raw.columns).zip(self.source.iter()).all(|((name, column), source)| {
                name == &source.name && column.dtype() == source.dtype
            });
        if exact {
            return Ok(Cow::Borrowed(raw));
        }
        let names = self.source.iter().map(|source| source.name.clone()).collect();
        let columns = self.source.iter().map(|source| Column::na_of(source.dtype, 0)).collect::<Result<Vec<_>>>()?;
        let schema = DataFrame::new(names, columns, Some(raw.index.slice(0, 0)))?;
        schema.admit_data_rows(raw)
    }

    pub(in crate::dataframe) fn prepare<'f, 'r>(
        &'f mut self,
        current: &'f mut DataFrame,
        before: &'f mut DataFrame,
        raw: &'r DataFrame,
        ops: &'r [(usize, usize, CombineOp)],
        replace: bool,
    ) -> Result<PreparedCheckpoint<'f, 'r>> {
        before.check_fold_positions(0, raw, Some(0), ops)?;
        if current.names != before.names || raw.height != 1
            || raw.width() != self.source.len() || ops.iter().enumerate().any(|(i, &(_, from, _))| from != i)
        {
            return Err(schema_error());
        }
        self.check_continuation(current, 0, raw, 0, ops)?;
        for (&(dst, _, op), source) in ops.iter().zip(self.source.iter()) {
            if before.computed.contains_key(source.name.as_str()) {
                return Err(schema_error());
            }
            if before.columns[dst].dtype() != op.result_dtype(source.dtype) {
                return Err(VolasError::DType(format!("fold checkpoint dtypes differ for {:?}", source.name)));
            }
        }
        Ok(PreparedCheckpoint { checkpoint: self, current, before: Some(before), raw, raw_row: 0, ops, replace, layout: None })
    }

    pub(in crate::dataframe) fn prepare_forming<'f, 'r>(
        &'f mut self,
        current: &'f mut DataFrame,
        row: usize,
        raw: &'r DataFrame,
        raw_row: usize,
        ops: &'r [(usize, usize, CombineOp)],
        options: ReductionOptions,
    ) -> Result<PreparedCheckpoint<'f, 'r>> {
        self.check_continuation(current, row, raw, raw_row, ops)?;
        if self.options != options {
            return Err(spec_error());
        }
        Ok(PreparedCheckpoint { checkpoint: self, current, before: None, raw, raw_row, ops, replace: false, layout: None })
    }

    fn check_continuation(
        &self,
        current: &DataFrame,
        row: usize,
        raw: &DataFrame,
        raw_row: usize,
        ops: &[(usize, usize, CombineOp)],
    ) -> Result<()> {
        current.check_fold_positions(row, raw, Some(raw_row), ops)?;
        if ops.len() != self.source.len() {
            return Err(schema_error());
        }
        for (&(dst, from, op), source) in ops.iter().zip(self.source.iter()) {
            if raw.names[from] != source.name || current.names[dst] != source.name || op != source.op
                || raw.computed.contains_key(source.name.as_str()) || current.computed.contains_key(source.name.as_str())
            {
                return Err(schema_error());
            }
            let output = op.result_dtype(source.dtype);
            if raw.columns[from].dtype() != source.dtype || current.columns[dst].dtype() != output {
                return Err(VolasError::DType(format!("fold checkpoint dtypes differ for {:?}", source.name)));
            }
        }
        Ok(())
    }

    fn candidate(
        &self,
        raw: &DataFrame,
        raw_row: usize,
        ops: &[(usize, usize, CombineOp)],
        replace: bool,
        budget: &mut MemoryBudget,
    ) -> Result<(FoldBranch, Vec<FoldCellValue<Arc<str>>>)> {
        let base = if replace { self.previous.as_deref() } else { Some(self.current.as_ref()) };
        let width = self.source.len();
        let mut values = reserve_values(width, budget)?;
        let mut candidate = reserve_branch(width, budget)?;
        for (i, (source, &(_, from, _))) in self.source.iter().zip(ops).enumerate() {
            let mut state = match base {
                Some(base) => {
                    let mut scratch = budget.scope();
                    base[i].try_clone_in(&mut scratch)?
                }
                None => ColumnFold::new(source.dtype, source.op, self.options, budget)?,
            };
            state.push(observation(&raw.columns[from], raw_row, source.op), budget, retain_text)?;
            values.push(state.finish()?);
            candidate.push(state);
        }
        Ok((Arc::new(candidate), values))
    }
}

impl<'a, 'p> AdmittedBar<'a, 'p> {
    /// Seed a new period from its admitted first bar.
    pub fn seed_checkpoint(&self, budget: &mut MemoryBudget) -> Result<CheckpointFold> {
        self.layout.seed_checkpoint(&self.rows, &[0], budget)
    }

    /// Bind the input and both visible snapshots to the typed checkpoint.
    pub fn prepare_checkpoint<'f, 'r>(
        &'r self,
        current: &'f mut DataFrame,
        before: &'f mut DataFrame,
        ops: &'r [(usize, usize, CombineOp)],
        checkpoint: &'f mut CheckpointFold,
        replace: bool,
    ) -> Result<PreparedCheckpoint<'f, 'r>> {
        checkpoint.check_bar(self)?;
        let mut prepared = checkpoint.prepare(current, before, &self.rows, ops, replace)?;
        prepared.layout = Some(self.layout);
        Ok(prepared)
    }
}

/// A proposed push tied to the input, checkpoint and aggregate snapshots.
pub struct PreparedCheckpoint<'f, 'r> {
    checkpoint: &'f mut CheckpointFold,
    current: &'f mut DataFrame,
    before: Option<&'f mut DataFrame>,
    raw: &'r DataFrame,
    raw_row: usize,
    ops: &'r [(usize, usize, CombineOp)],
    replace: bool,
    layout: Option<&'r FoldLayout>,
}

impl PreparedCheckpoint<'_, '_> {
    pub fn land<T>(self, budget: &mut MemoryBudget, reserve_raw: impl FnOnce(&mut MemoryBudget) -> Result<T>) -> Result<T> {
        self.commit(None, budget, reserve_raw)
    }

    pub fn fold<T>(
        self,
        target: &mut DataFrame,
        budget: &mut MemoryBudget,
        reserve_raw: impl FnOnce(&mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        self.commit(Some(target), budget, reserve_raw)
    }

    fn commit<T>(
        self,
        target: Option<&mut DataFrame>,
        budget: &mut MemoryBudget,
        reserve_raw: impl FnOnce(&mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        let Self { checkpoint, current, before, raw, raw_row, ops, replace, layout } = self;
        let projected = match target.as_deref() {
            Some(frame) => {
                last(frame)?;
                let layout = layout.ok_or_else(schema_error)?;
                Some(match &layout.target {
                    Some(projection) => {
                        if !Arc::ptr_eq(&projection.names, &frame.names) {
                            return Err(schema_error());
                        }
                        layout.check_schema(frame, true)?;
                        Cow::Borrowed(projection)
                    }
                    None => Cow::Owned(layout.target_for(frame)?),
                })
            }
            None => None,
        };

        let mut budget = budget.scope();
        let (candidate, values) = checkpoint.candidate(raw, raw_row, ops, replace, &mut budget)?;
        let previous = if replace || before.is_none() {
            None
        } else {
            let mut values = reserve_values(ops.len(), &mut budget)?;
            for state in checkpoint.current.iter() {
                values.push(state.finish()?);
            }
            Some(values)
        };
        let previous_output = || previous.iter().flatten().map(FoldCellValue::as_fold_value);
        let mut mat = MaterializationPlan::new("column write bytes", current.height);
        let output = || values.iter().map(FoldCellValue::as_fold_value);

        for (&(dst, _, _), value) in ops.iter().zip(output()) {
            current.check_fold_history(dst, value)?;
        }
        if let Some(before) = before.as_deref() {
            for (&(dst, _, _), value) in ops.iter().zip(previous_output()) {
                before.check_fold_history(dst, value)?;
            }
        }
        if let (Some(frame), Some(projected)) = (target.as_deref(), projected.as_deref()) {
            for (&(dst, _, _), value) in projected.ops.iter().zip(output()) {
                frame.check_fold_history(dst, value)?;
            }
        }

        let current_plan = FoldTargetPlan::new(current, ops, output(), &mut mat)?;
        let before_plan = match before.as_deref().filter(|_| previous.is_some()) {
            Some(before) => Some(FoldTargetPlan::new(before, ops, previous_output(), &mut mat)?),
            None => None,
        };
        let target_plan = match (target.as_deref(), projected.as_deref()) {
            (Some(frame), Some(projected)) => Some(FoldTargetPlan::new(frame, &projected.ops, output(), &mut mat)?),
            _ => None,
        };
        let mut admitted = mat.admit(&mut budget)?;
        let current = current_plan.reserve(current, ops, &mut admitted, &mut budget)?;
        let before = match (before, before_plan.as_ref()) {
            (Some(before), Some(plan)) => Some(plan.reserve(before, ops, &mut admitted, &mut budget)?),
            _ => None,
        };
        let target = match (target, target_plan.as_ref(), projected.as_deref()) {
            (Some(frame), Some(plan), Some(projected)) => Some(plan.reserve(frame, &projected.ops, &mut admitted, &mut budget)?),
            _ => None,
        };
        let raw = reserve_raw(&mut budget)?;
        if let Some(before) = before {
            before.land(previous_output());
        }
        current.land(output());
        if let Some(target) = target {
            target.land(output());
        }
        let old = std::mem::replace(&mut checkpoint.current, candidate);
        if !replace {
            checkpoint.previous = Some(old);
        }
        admitted.finish();
        Ok(raw)
    }
}

fn observation(col: &Column, row: usize, op: CombineOp) -> FoldValue<'_> {
    if op == CombineOp::Count {
        if col.is_valid_in_bounds(row) { FoldValue::Number(Scalar::Bool(true)) } else { FoldValue::Missing }
    } else {
        col.fold_value_at(row)
    }
}

fn reserve_values(width: usize, budget: &mut MemoryBudget) -> Result<Vec<FoldCellValue<Arc<str>>>> {
    budget.charge_persistent(
        width, width as u128 * std::mem::size_of::<FoldCellValue<Arc<str>>>() as u128,
        "fold candidate values",
    )?;
    crate::reserve_rows(width, "fold candidate values")
}

fn reserve_branch(width: usize, budget: &mut MemoryBudget) -> Result<Vec<FoldState>> {
    let bytes = width as u128 * std::mem::size_of::<FoldState>() as u128
        + std::mem::size_of::<(Vec<FoldState>, usize, usize)>() as u128;
    budget.charge_persistent(width, bytes, "fold checkpoint state")?;
    crate::reserve_rows(width, "fold checkpoint state")
}

fn retain_text(text: &str, budget: &mut MemoryBudget) -> Result<Arc<str>> {
    let bytes = text.len() as u128 + std::mem::size_of::<[usize; 2]>() as u128;
    budget.charge_persistent(1, bytes, "fold checkpoint text")?;
    Ok(Arc::from(text))
}

fn spec_error() -> VolasError {
    VolasError::Value("period aggregate bar must keep its aggregation spec".into())
}
