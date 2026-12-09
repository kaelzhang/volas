//! Budgeted branches of an open-period reduction.
use super::*;
use crate::column::fold::{numeric_result, numeric_value, ColumnFold, FoldCellValue, FoldValue};
use crate::dataframe::admit_prepare::FoldTargetPlan;
use crate::materialization::state::{share_bytes, StateShare};
use crate::Scalar;

#[derive(Clone)]
struct FoldText(StateShare<String>);

impl AsRef<str> for FoldText {
    fn as_ref(&self) -> &str { self.0.get() }
}

type FoldState = ColumnFold<FoldText>;
type FoldBranch = StateShare<Vec<FoldState>>;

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
                previous.push(state.try_clone_in(&mut budget)?);
            }
            state.push(observation(col, last, source.op), &mut budget, retain_text)?;
            current.push(state);
        }
        budget.commit();
        Ok(CheckpointFold {
            source: self.source.clone(),
            options: self.options,
            current: own_branch(current)?,
            previous: previous.map(own_branch).transpose()?,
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

    // Keep per-column state advancement measurable separately from landing.
    #[inline(never)]
    fn candidate(
        &self,
        raw: &DataFrame,
        raw_row: usize,
        ops: &[(usize, usize, CombineOp)],
        replace: bool,
        budget: &mut MemoryBudget,
        history: &mut CandidateHistory<'_>,
    ) -> Result<(FoldBranch, Vec<FoldCellValue<FoldText>>)> {
        let base = if replace { self.previous.as_ref().map(StateShare::get) } else { Some(self.current.get()) };
        let width = self.source.len();
        let mut values = reserve_values(width, budget)?;
        let mut candidate = reserve_branch(width, budget)?;
        for (i, (source, &(dst, from, _))) in self.source.iter().zip(ops).enumerate() {
            let mut state = match base {
                Some(base) => base[i].try_clone_in(budget)?,
                None => ColumnFold::new(source.dtype, source.op, self.options, budget)?,
            };
            let input = observation(&raw.columns[from], raw_row, source.op);
            let value = history.advance_column(&mut state, input, budget, i, dst)?;
            values.push(value);
            candidate.push(state);
        }
        Ok((own_branch(candidate)?, values))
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

struct CandidateHistory<'a> {
    current: &'a DataFrame,
    current_branch: &'a FoldBranch,
    previous: Option<(&'a DataFrame, &'a mut Vec<FoldCellValue<FoldText>>)>,
    display: Option<(&'a DataFrame, &'a FoldTarget)>,
}

impl CandidateHistory<'_> {
    // Advance and check one column before the candidate visits the next one.
    #[inline(never)]
    fn advance_column(
        &mut self,
        state: &mut FoldState,
        input: FoldValue<'_>,
        budget: &mut MemoryBudget,
        i: usize,
        dst: usize,
    ) -> Result<FoldCellValue<FoldText>> {
        state.push(input, budget, retain_text)?;
        let value = state.finish()?;
        self.current.check_fold_history(dst, value.as_fold_value())?;
        if let Some((before, previous)) = &mut self.previous {
            let value = self.current_branch.get()[i].finish()?;
            before.check_fold_history(dst, value.as_fold_value())?;
            previous.push(value);
        }
        if let Some((frame, projected)) = self.display {
            frame.check_fold_history(projected.ops[i].0, value.as_fold_value())?;
        }
        Ok(value)
    }
}

impl PreparedCheckpoint<'_, '_> {
    // Keep the live forming entry, including branch reuse, visible in release assembly.
    #[inline(never)]
    pub(in crate::dataframe) fn land_forming(mut self, budget: &mut MemoryBudget) -> Result<()> {
        if self.reuse_forming_branch(budget)? {
            return Ok(());
        }
        self.land(budget, |_| Ok(()))
    }

    fn reuse_forming_branch(&mut self, budget: &mut MemoryBudget) -> Result<bool> {
        let [op @ (dst, from, _)] = *self.ops else { return Ok(false) };
        let Some(previous) = self.checkpoint.previous.as_mut() else { return Ok(false) };
        let Some(previous_states) = previous.get_mut() else { return Ok(false) };
        let ColumnFold::Numeric { dtype, fold } = &self.checkpoint.current.get()[0] else { return Ok(false) };
        let ColumnFold::Numeric { fold: next, .. } = &mut previous_states[0] else { return Ok(false) };
        let frame = &mut self.current;
        let value = numeric_value(*dtype, self.raw.columns[from].fold_value_at(self.raw_row));
        let committed = fold.reuse_sum_branch(next, value, budget, |output, budget| {
            let output = numeric_result::<&str>(*dtype, output)?;
            let value = output.as_fold_value();
            if !value.is_valid() || !frame.columns[dst].growth_is_prepared(0, true) {
                return Ok(false);
            }
            frame.check_fold_history(dst, value)?;
            let source = frame.prepare_fold_source(frame.fold_value_changed(dst, value), budget)?;
            frame.commit_fold_values(&[op], [value], source);
            Ok(true)
        })?;
        if committed {
            std::mem::swap(&mut self.checkpoint.current, previous);
        }
        Ok(committed)
    }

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
        let mut previous = (!replace && before.is_some())
            .then(|| reserve_values(ops.len(), &mut budget)).transpose()?;
        let mut history = CandidateHistory {
            current,
            current_branch: &checkpoint.current,
            previous: before.as_deref().zip(previous.as_mut()),
            display: target.as_deref().zip(projected.as_deref()),
        };
        let (candidate, values) = checkpoint.candidate(raw, raw_row, ops, replace, &mut budget, &mut history)?;
        let previous_output = || previous.iter().flatten().map(FoldCellValue::as_fold_value);
        let mut mat = MaterializationPlan::new("column write bytes", current.height);
        let output = || values.iter().map(FoldCellValue::as_fold_value);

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

fn reserve_values(width: usize, budget: &mut MemoryBudget) -> Result<Vec<FoldCellValue<FoldText>>> {
    budget.charge_persistent(
        width, width as u128 * std::mem::size_of::<FoldCellValue<FoldText>>() as u128,
        "fold candidate values",
    )?;
    crate::reserve_rows(width, "fold candidate values")
}

fn reserve_branch(width: usize, budget: &mut MemoryBudget) -> Result<Vec<FoldState>> {
    let bytes = width as u128 * std::mem::size_of::<FoldState>() as u128
        + share_bytes::<Vec<FoldState>>() as u128;
    budget.charge_persistent(width, bytes, "fold checkpoint state")?;
    crate::reserve_rows(width, "fold checkpoint state")
}

fn own_branch(states: Vec<FoldState>) -> Result<FoldBranch> {
    StateShare::try_new(states, None, "fold checkpoint state")
}

fn retain_text(text: &str, budget: &mut MemoryBudget) -> Result<FoldText> {
    const ROLE: &str = "fold checkpoint text";
    let mut scope = budget.scope();
    scope.charge_persistent(1, text.len() as u128 + share_bytes::<String>() as u128, ROLE)?;
    let mut copy = String::new();
    copy.try_reserve_exact(text.len())
        .map_err(|_| crate::materialization::reservation_error(text.len(), ROLE))?;
    copy.push_str(text);
    let text = FoldText(StateShare::try_new(copy, None, ROLE)?);
    scope.commit();
    Ok(text)
}

fn spec_error() -> VolasError {
    VolasError::Value("period aggregate bar must keep its aggregation spec".into())
}
