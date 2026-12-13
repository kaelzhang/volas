//! Budgeted branches of an open-period reduction.

use std::sync::OnceLock;

use super::*;
use volas_core::{
    column::fold::{ColumnFold, FoldCellValue, FoldValue},
    dataframe::FoldTargetPlan,
    materialization::{
        reservation_error,
        state::{share_bytes, StateShare},
    },
    DType, Scalar,
};

#[derive(Clone)]
struct FoldText(StateShare<String>);

impl FoldText {
    fn retained_bytes(&self) -> u128 {
        self.0.get().len() as u128 + share_bytes::<String>() as u128
    }

    fn identity(&self) -> usize {
        self.0.identity()
    }
}

impl AsRef<str> for FoldText {
    fn as_ref(&self) -> &str {
        self.0.get()
    }
}

type FoldState = ColumnFold<FoldText>;

struct BranchEntry {
    state: FoldState,
    text: Option<FoldText>,
}

type FoldBranch = StateShare<Vec<BranchEntry>>;

/// The full current reduction and the state immediately before the latest bar.
/// Cloning shares immutable branches. A candidate only copies the selected branch.
#[derive(Clone)]
pub(crate) struct CheckpointFold {
    source: Arc<Vec<SourceColumn>>,
    options: ReductionOptions,
    current: FoldBranch,
    previous: Option<FoldBranch>,
}

impl FoldLayout {
    /// Build both branches from admitted raw positions in their input order.
    pub(crate) fn seed_checkpoint(
        &self,
        rows: &DataFrame,
        positions: &[usize],
        budget: &mut MemoryBudget,
    ) -> Result<CheckpointFold> {
        self.check_schema(rows)?;
        if positions.iter().any(|&row| row >= rows.height()) {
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
        for (source, col) in self.source.iter().zip(rows.columns()) {
            let mut state = ColumnFold::new(source.dtype, source.op, self.options, &mut budget)?;
            for &row in prefix {
                state.push(observation(col, row, source.op), &mut budget, |text, _| {
                    Ok(text)
                })?;
            }
            let mut prev_text: Option<FoldText> = None;
            let mut state = state.try_map_text(|text| {
                let retained = retain_text(text, &mut budget)?;
                prev_text = Some(retained.clone());
                Ok(retained)
            })?;
            if let Some(previous) = &mut previous {
                previous.push(BranchEntry {
                    state: state.try_clone_in(&mut budget)?,
                    text: prev_text.clone(),
                });
            }
            let mut curr_text = prev_text;
            state.push(observation(col, last, source.op), &mut budget, |text, b| {
                let retained = retain_text(text, b)?;
                curr_text = Some(retained.clone());
                Ok(retained)
            })?;
            current.push(BranchEntry {
                state,
                text: curr_text,
            });
        }
        let current = own_branch(current)?;
        let previous = previous.map(own_branch).transpose()?;
        budget.commit();
        Ok(CheckpointFold {
            source: self.source.clone(),
            options: self.options,
            current,
            previous,
        })
    }
}

impl CheckpointFold {
    #[cfg(test)]
    pub(crate) fn has_previous(&self) -> bool {
        self.previous.is_some()
    }

    #[cfg(test)]
    pub(crate) fn branch_storage_bytes(width: usize) -> u128 {
        (width as u128).saturating_mul(std::mem::size_of::<BranchEntry>() as u128)
            .saturating_add(share_bytes::<Vec<BranchEntry>>() as u128)
    }

    /// Measured retained heap bytes of both checkpoint branches (branch vectors,
    /// `StateShare` headers, `ColumnFold` float-sum accumulators, and retained
    /// `FoldText` buffers deduplicated when shared between `current` and `previous`).
    pub(crate) fn retained_bytes(&self) -> u128 {
        let mut total = branch_bytes(&self.source, &self.current, None);
        if let Some(previous) = &self.previous {
            total = total.saturating_add(branch_bytes(&self.source, previous, Some(&self.current)));
        }
        total
    }

    /// Check the admitted bar's raw schema and effective aggregation identity.
    pub(crate) fn check_bar(&self, bar: &AdmittedBar<'_, '_>) -> Result<()> {
        if !Arc::ptr_eq(&self.source, &bar.layout.source) {
            if self.source.len() != bar.layout.source.len() {
                return Err(schema_error());
            }
            for (expected, incoming) in self.source.iter().zip(bar.layout.source.iter()) {
                if expected.name != incoming.name {
                    return Err(schema_error());
                }
                if expected.dtype != incoming.dtype {
                    return Err(VolasError::DType(format!(
                        "fold raw dtype differs for {:?}",
                        expected.name
                    )));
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

    fn prepare<'f, 'r>(
        &'f mut self,
        current: &'f mut DataFrame,
        before: &'f mut DataFrame,
        raw: &'r DataFrame,
        ops: &'r [(usize, usize, CombineOp)],
        replace: bool,
    ) -> Result<PreparedCheckpoint<'f, 'r>> {
        let width = self.source.len();
        if current.height() != 1 || before.height() != 1 || raw.height() != 1 {
            return Err(VolasError::Shape(
                "fold requires the last target row and an in-bounds source row".into(),
            ));
        }
        if ops.len() != width
            || raw.width() != width
            || current.width() != width
            || before.width() != width
            || current.names() != before.names()
        {
            return Err(schema_error());
        }
        for (i, (&(dst, from, op), source)) in ops.iter().zip(self.source.iter()).enumerate() {
            if dst != i
                || from != i
                || raw.names()[i] != source.name
                || current.names()[i] != source.name
                || op != source.op
            {
                return Err(schema_error());
            }
            let output = op.result_dtype(source.dtype);
            if raw.columns()[i].dtype() != source.dtype
                || current.columns()[i].dtype() != output
                || before.columns()[i].dtype() != output
            {
                return Err(VolasError::DType(format!(
                    "fold checkpoint dtypes differ for {:?}",
                    source.name
                )));
            }
        }
        Ok(PreparedCheckpoint {
            checkpoint: self,
            current,
            before,
            raw,
            ops,
            replace,
        })
    }

    // Keep per-column state advancement measurable separately from landing.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn candidate(
        &self,
        raw: &DataFrame,
        raw_row: usize,
        dst_names: &[String],
        ops: &[(usize, usize, CombineOp)],
        replace: bool,
        budget: &mut MemoryBudget,
        mut previous: Option<&mut Vec<FoldCellValue<FoldText>>>,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(FoldBranch, Vec<FoldCellValue<FoldText>>)> {
        let base = if replace {
            self.previous.as_ref().map(StateShare::get)
        } else {
            Some(self.current.get())
        };
        let width = self.source.len();
        let mut scope = budget.scope();
        let mut values = reserve_values(width, &scope)?;
        let mut candidate = reserve_branch(width, &mut scope)?;
        for (i, (source, &(dst, from, _))) in self.source.iter().zip(ops).enumerate() {
            let (mut state, mut text) = match base {
                Some(base) => (
                    base[i].state.try_clone_in(&mut scope)?,
                    base[i].text.clone(),
                ),
                None => (
                    ColumnFold::new(source.dtype, source.op, self.options, &mut scope)?,
                    None,
                ),
            };
            let input = observation(&raw.columns()[from], raw_row, source.op);
            state.push(input, &mut scope, |s, b| {
                let retained = retain_text(s, b)?;
                text = Some(retained.clone());
                Ok(retained)
            })?;
            let value = state.finish_in_budget(&scope)?;
            if let volas_core::column::fold::FoldValue::Number(volas_core::Scalar::I64(v)) =
                value.as_fold_value()
            {
                check_i64(&dst_names[dst], v)?;
            }
            if let Some(prev) = previous.as_deref_mut() {
                prev.push(self.current.get()[i].state.finish_in_budget(&scope)?);
            }
            values.push(value);
            candidate.push(BranchEntry { state, text });
        }
        let branch = own_branch(candidate)?;
        scope.commit();
        Ok((branch, values))
    }
}

impl<'a, 'p> AdmittedBar<'a, 'p> {
    /// Seed a new period from its admitted first bar.
    pub(crate) fn seed_checkpoint(&self, budget: &mut MemoryBudget) -> Result<CheckpointFold> {
        self.layout.seed_checkpoint(&self.rows, &[0], budget)
    }

    /// Bind the input and both visible snapshots to the typed checkpoint.
    pub(crate) fn prepare_checkpoint<'f, 'r>(
        &'r self,
        current: &'f mut DataFrame,
        before: &'f mut DataFrame,
        ops: &'r [(usize, usize, CombineOp)],
        checkpoint: &'f mut CheckpointFold,
        replace: bool,
    ) -> Result<PreparedCheckpoint<'f, 'r>> {
        checkpoint.check_bar(self)?;
        checkpoint.prepare(current, before, &self.rows, ops, replace)
    }
}

/// A proposed push tied to the input, checkpoint and aggregate snapshots.
pub(crate) struct PreparedCheckpoint<'f, 'r> {
    checkpoint: &'f mut CheckpointFold,
    current: &'f mut DataFrame,
    before: &'f mut DataFrame,
    raw: &'r DataFrame,
    ops: &'r [(usize, usize, CombineOp)],
    replace: bool,
}

impl PreparedCheckpoint<'_, '_> {
    #[cfg(test)]
    pub(crate) fn land<T>(
        self,
        budget: &mut MemoryBudget,
        reserve_raw: impl FnOnce(&mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        self.land_checked(budget, reserve_raw, &mut |_, _| Ok(()))
    }

    pub(crate) fn land_checked<T>(
        self,
        budget: &mut MemoryBudget,
        reserve_raw: impl FnOnce(&mut MemoryBudget) -> Result<T>,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<T> {
        let Self {
            checkpoint,
            current,
            before,
            raw,
            ops,
            replace,
        } = self;
        let mut budget = budget.scope();
        let mut previous = (!replace)
            .then(|| reserve_values(ops.len(), &budget))
            .transpose()?;
        let (candidate, values) = checkpoint.candidate(
            raw,
            0,
            current.names(),
            ops,
            replace,
            &mut budget,
            previous.as_mut(),
            check_i64,
        )?;
        let previous_output = || previous.iter().flatten().map(FoldCellValue::as_fold_value);
        let mut mat = MaterializationPlan::new("column write bytes", current.height());
        let output = || values.iter().map(FoldCellValue::as_fold_value);

        let current_plan = FoldTargetPlan::new(current, ops, output(), &mut mat)?;
        let before_plan = previous
            .is_some()
            .then(|| FoldTargetPlan::new(before, ops, previous_output(), &mut mat))
            .transpose()?;
        let mut admitted = mat.admit(&mut budget)?;
        let current = current_plan.reserve(current, ops, &mut admitted)?;
        let before = before_plan
            .as_ref()
            .map(|plan| plan.reserve(before, ops, &mut admitted))
            .transpose()?;
        let raw = reserve_raw(&mut budget)?;
        if let Some(before) = before {
            before.land(previous_output());
        }
        current.land(output());
        let old = std::mem::replace(&mut checkpoint.current, candidate);
        if !replace {
            checkpoint.previous = Some(old);
        }
        admitted.finish();
        budget.commit();
        Ok(raw)
    }
}

fn observation(col: &Column, row: usize, op: CombineOp) -> FoldValue<'_> {
    if op == CombineOp::Count {
        if col.is_valid(row) {
            FoldValue::Number(Scalar::Bool(true))
        } else {
            FoldValue::Missing
        }
    } else {
        col.fold_value_at(row)
    }
}

fn reserve_values(width: usize, budget: &MemoryBudget) -> Result<Vec<FoldCellValue<FoldText>>> {
    budget.check_transient(
        width,
        width as u128 * std::mem::size_of::<FoldCellValue<FoldText>>() as u128,
        "fold candidate values",
    )?;
    reserve_rows(width, "fold candidate values")
}

fn float_sum_accumulator_bytes() -> u128 {
    static BYTES: OnceLock<u128> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mut probe = MemoryBudget::host_default();
        let _ = ColumnFold::<()>::new(
            DType::F64,
            CombineOp::Sum,
            ReductionOptions::default(),
            &mut probe,
        );
        probe.committed()
    })
}

fn branch_bytes(
    source: &[SourceColumn],
    branch: &FoldBranch,
    dedup_against: Option<&FoldBranch>,
) -> u128 {
    let entries = branch.get();
    let other = dedup_against.map(StateShare::get);
    let mut total = (entries.capacity() as u128)
        .saturating_mul(std::mem::size_of::<BranchEntry>() as u128)
        .saturating_add(share_bytes::<Vec<BranchEntry>>() as u128);
    let sum_bytes = float_sum_accumulator_bytes();
    for (i, (col, entry)) in source.iter().zip(entries.iter()).enumerate() {
        if col.dtype.is_float() && col.op == CombineOp::Sum {
            total = total.saturating_add(sum_bytes);
        }
        if let Some(text) = &entry.text {
            let shared = other
                .and_then(|o| o.get(i))
                .and_then(|o| o.text.as_ref())
                .is_some_and(|o| o.identity() == text.identity());
            if !shared {
                total = total.saturating_add(text.retained_bytes());
            }
        }
    }
    total
}

fn reserve_branch(
    width: usize,
    scope: &mut volas_core::BudgetScope<'_>,
) -> Result<Vec<BranchEntry>> {
    let bytes = width as u128 * std::mem::size_of::<BranchEntry>() as u128
        + share_bytes::<Vec<BranchEntry>>() as u128;
    scope.charge_persistent(width, bytes, "fold checkpoint state")?;
    reserve_rows(width, "fold checkpoint state")
}

fn own_branch(states: Vec<BranchEntry>) -> Result<FoldBranch> {
    #[cfg(test)]
    tests::maybe_fail_own_branch()?;
    StateShare::try_new(states, None, "fold checkpoint state")
}

fn retain_text(text: &str, budget: &mut MemoryBudget) -> Result<FoldText> {
    const ROLE: &str = "fold checkpoint text";
    let mut scope = budget.scope();
    scope.charge_persistent(
        1,
        text.len() as u128 + share_bytes::<String>() as u128,
        ROLE,
    )?;
    let mut copy = String::new();
    copy.try_reserve_exact(text.len())
        .map_err(|_| reservation_error(text.len(), ROLE))?;
    copy.push_str(text);
    let text = FoldText(StateShare::try_new(copy, None, ROLE)?);
    scope.commit();
    Ok(text)
}

fn spec_error() -> VolasError {
    VolasError::Value("period aggregate bar must keep its aggregation spec".into())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use volas_core::{Column, DataFrame, MemoryBudget, ReductionOptions};
    use crate::fold_input::FoldLayout;
    use super::*;

    thread_local! {
        static FAIL_OWN_BRANCH: Cell<bool> = const { Cell::new(false) };
    }

    struct FailOwnBranchGuard;
    impl Drop for FailOwnBranchGuard {
        fn drop(&mut self) {
            FAIL_OWN_BRANCH.with(|flag| flag.set(false));
        }
    }

    pub(super) fn maybe_fail_own_branch() -> Result<()> {
        if FAIL_OWN_BRANCH.with(|flag| flag.replace(false)) {
            return Err(reservation_error(1, "fold checkpoint state"));
        }
        Ok(())
    }

    #[test]
    fn seed_checkpoint_own_branch_failure_rolls_back_budget() {
        let rows = DataFrame::new(
            vec!["x".into()],
            vec![Column::i64(vec![1, 2])],
            None,
        )
        .unwrap();
        let layout = FoldLayout::new(&rows, |_| CombineOp::Sum, ReductionOptions::default()).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
        let before = budget.committed();
        FAIL_OWN_BRANCH.with(|flag| flag.set(true));
        let _guard = FailOwnBranchGuard;
        let res = layout.seed_checkpoint(&rows, &[0, 1], &mut budget);
        assert!(res.is_err(), "injected own_branch failure must fail seed_checkpoint");
        assert_eq!(
            budget.committed(),
            before,
            "failed seed_checkpoint must not leak persistent bytes into budget",
        );
    }
}
