//! Budgeted branches of an open-period reduction.

use super::*;
use crate::forming_bar::{clone_frame, CheckpointLanding};
use volas_core::{
    column::fold::{ColumnFold, FoldCellValue},
    dataframe::FoldTargetPlan,
    materialization::{
        reservation_error,
        state::{share_bytes, StateShare},
    },
};

#[derive(Clone)]
struct FoldText(StateShare<String>);

impl FoldText {
    fn retained_bytes(&self) -> u128 {
        self.0.get().capacity() as u128 + share_bytes::<String>() as u128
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
    pub(crate) layout: FoldLayout,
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
        let mut current = reserve_branch(self.source.get().len(), &mut budget)?;
        let mut previous = if prefix.is_empty() {
            None
        } else {
            Some(reserve_branch(self.source.get().len(), &mut budget)?)
        };
        for (source, col) in self.source.get().iter().zip(rows.columns()) {
            let mut state = ColumnFold::new(source.dtype, source.op, self.options, &mut budget)?;
            for &row in prefix {
                state.push(col.fold_value_at(row), &mut budget, |text, _| {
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
            state.push(col.fold_value_at(last), &mut budget, |text, b| {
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
            layout: self.clone(),
            current,
            previous,
        })
    }
}

impl CheckpointFold {
    /// Heap used by the layout, branches and their deduplicated text payloads.
    pub(crate) fn coexisting_bytes(&self, other: Option<&Self>) -> u128 {
        checkpoint_bytes([
            Some((&self.layout, &self.current)),
            self.previous.as_ref().map(|branch| (&self.layout, branch)),
            other.map(|fold| (&fold.layout, &fold.current)),
            other.and_then(|fold| fold.previous.as_ref().map(|branch| (&fold.layout, branch))),
        ])
    }

    /// Check the admitted bar's raw schema and effective aggregation identity.
    pub(crate) fn check_bar(&self, bar: &AdmittedBar<'_, '_>) -> Result<()> {
        let expected = &self.layout;
        let incoming = bar.layout;
        if expected.source.identity() != incoming.source.identity() {
            if expected.raw.as_slice() != incoming.raw.as_slice() {
                return Err(schema_error());
            }
            for ((name, expected), incoming) in expected.raw.iter()
                .zip(expected.source.get()).zip(incoming.source.get())
            {
                if expected.dtype != incoming.dtype {
                    return Err(VolasError::DType(format!("fold raw dtype differs for {name:?}")));
                }
                if expected.op != incoming.op {
                    return Err(spec_error());
                }
            }
        }
        if expected.options != incoming.options {
            return Err(spec_error());
        }
        Ok(())
    }

    fn prepare<'f, 'r, O>(
        &'f mut self,
        current: &'f mut DataFrame,
        raw: &'r DataFrame,
        ops: O,
        replace: bool,
    ) -> Result<PreparedCheckpoint<'f, 'r>>
    where
        O: IntoIterator,
        O::IntoIter: ExactSizeIterator,
        O::Item: std::borrow::Borrow<(usize, usize, CombineOp)>,
    {
        let ops = ops.into_iter();
        let source = self.layout.source.get();
        let width = source.len();
        if current.height() != 1 || raw.height() != 1 {
            return Err(VolasError::Shape(
                "fold requires the last target row and an in-bounds source row".into(),
            ));
        }
        if ops.len() != width || raw.width() != width || current.width() != width {
            return Err(schema_error());
        }
        for (i, (operation, source)) in ops.zip(source).enumerate() {
            let &(dst, from, op) = std::borrow::Borrow::borrow(&operation);
            let name = &self.layout.raw[i];
            if dst != i
                || from != i
                || &raw.names()[i] != name
                || &current.names()[i] != name
                || op != source.op
            {
                return Err(schema_error());
            }
            let output = op.result_dtype(source.dtype);
            if raw.columns()[i].dtype() != source.dtype
                || current.columns()[i].dtype() != output
            {
                return Err(VolasError::DType(format!(
                    "fold checkpoint dtypes differ for {name:?}"
                )));
            }
        }
        Ok(PreparedCheckpoint {
            checkpoint: self,
            current,
            raw,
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
        replace: bool,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(FoldBranch, Vec<FoldCellValue<FoldText>>)> {
        let base = if replace {
            self.previous.as_ref().map(StateShare::get)
        } else {
            Some(self.current.get())
        };
        let source = self.layout.source.get();
        let width = source.len();
        let mut scope = budget.scope();
        let value_bytes = width as u128 * size_of::<FoldCellValue<FoldText>>() as u128;
        scope.charge_persistent(width, value_bytes, "fold candidate values")?;
        let mut values = reserve_rows(width, "fold candidate values")?;
        let mut candidate = reserve_branch(width, &mut scope)?;
        for (i, source) in source.iter().enumerate() {
            let (mut state, mut text) = match base {
                Some(base) => (
                    base[i].state.try_clone_in(&mut scope)?,
                    base[i].text.clone(),
                ),
                None => (
                    ColumnFold::new(source.dtype, source.op, self.layout.options, &mut scope)?,
                    None,
                ),
            };
            let input = raw.columns()[i].fold_value_at(raw_row);
            state.push(input, &mut scope, |s, b| {
                let retained = retain_text(s, b)?;
                text = Some(retained.clone());
                Ok(retained)
            })?;
            let value = state.finish_in_budget(&scope)?;
            if let volas_core::column::fold::FoldValue::Number(volas_core::Scalar::I64(v)) =
                value.as_fold_value()
            {
                check_i64(&dst_names[i], v)?;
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

    /// Bind the input and current visible snapshot to the typed checkpoint.
    pub(crate) fn prepare_checkpoint<'f, 'r, O>(
        &'r self,
        current: &'f mut DataFrame,
        ops: O,
        checkpoint: &'f mut CheckpointFold,
        replace: bool,
    ) -> Result<PreparedCheckpoint<'f, 'r>>
    where
        O: IntoIterator,
        O::IntoIter: ExactSizeIterator,
        O::Item: std::borrow::Borrow<(usize, usize, CombineOp)>,
    {
        checkpoint.check_bar(self)?;
        checkpoint.prepare(current, &self.rows, ops, replace)
    }
}

/// A proposed push tied to the input, checkpoint and aggregate snapshot.
pub(crate) struct PreparedCheckpoint<'f, 'r> {
    checkpoint: &'f mut CheckpointFold,
    current: &'f mut DataFrame,
    raw: &'r DataFrame,
    replace: bool,
}

impl PreparedCheckpoint<'_, '_> {
    pub(crate) fn land_checked<T, E: From<VolasError>>(
        self,
        budget: &mut MemoryBudget,
        raw_growth: u128,
        reserve_raw: impl FnOnce(&mut MemoryBudget) -> Result<(T, u128)>,
        landing: CheckpointLanding<'_, E>,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> std::result::Result<T, E> {
        const ROLE: &str = "forming bar";
        let Self { checkpoint, current, raw, replace } = self;
        let layout = checkpoint.layout.clone();
        let ops = || layout.operations();
        let mut scope = budget.scope();
        let imported = if let CheckpointLanding::Reserved(account, _) = &landing {
            let covered = account.reservation.covered_bytes(&scope);
            let imported = account.resident.saturating_sub(covered);
            scope.charge_persistent(account.rows, imported, ROLE)?;
            imported
        } else {
            0
        };
        let (candidate, values) = checkpoint.candidate(
            raw, 0, current.names(), replace, &mut scope, check_i64,
        )?;
        let output = || values.iter().map(FoldCellValue::as_fold_value);
        let mut mat = MaterializationPlan::new("column write bytes", current.height());
        let mut current_plan = FoldTargetPlan::new(current, ops(), output(), &mut mat)?;
        let mut staged = if landing.publishes() || mat.peak_bytes() > 0 || current.columns().iter().any(Column::has_missing) {
            Some(clone_frame(current, &mut scope, "frame columns")?)
        } else {
            None
        };
        if let Some(draft) = &staged {
            mat = MaterializationPlan::new("column write bytes", draft.height());
            current_plan = FoldTargetPlan::new(draft, ops(), output(), &mut mat)?;
        }

        // Admit both sets of storage before preparing either. The current plan
        // stays charged while the raw plan redeems the remaining headroom.
        let mut admitted = mat.admit(&mut scope)?;
        scope.check_transient(current.height(), raw_growth, ROLE)?;
        let (raw, raw_bytes) = reserve_raw(&mut scope)?;
        if let Some(draft) = &mut staged {
            current_plan.reserve(draft, ops(), &mut admitted)?.land(output());
        }
        let current_bytes = if matches!(landing, CheckpointLanding::Reserved(..)) {
            let candidate = staged.as_ref().unwrap_or(current);
            DataFrame::allocated_storage_bytes_in_budget(candidate.columns(), Some(candidate.index()), &mut scope)?
        } else {
            0
        };

        let mut direct = if staged.is_none() {
            Some(current_plan.reserve(current, ops(), &mut admitted)?)
        } else {
            None
        };
        if let CheckpointLanding::Reserved(account, publish) = landing {
            let previous = if replace {
                checkpoint.previous.as_ref()
            } else {
                Some(&checkpoint.current)
            };
            let branch_after = checkpoint_bytes([
                Some((&checkpoint.layout, &candidate)),
                previous.map(|branch| (&checkpoint.layout, branch)),
            ]);
            let after = account.fixed + raw_bytes + current_bytes + branch_after;
            let growth = scope.added_bytes().saturating_sub(imported);
            let peak = account.resident.saturating_add(growth);
            account.reservation.publish_from_scope(scope, account.rows, peak, after, ROLE, |budget| -> std::result::Result<(), E> {
                if let Some(publish) = publish {
                    publish(staged.as_ref().expect("publication has a staged aggregate row"), budget)?;
                }
                Ok(())
            })?;
        } else {
            scope.commit();
        }
        if let Some(direct) = direct.take() {
            direct.land(output());
        }
        drop(direct);
        if let Some(draft) = staged {
            *current = draft;
        }
        let old = std::mem::replace(&mut checkpoint.current, candidate);
        if !replace {
            checkpoint.previous = Some(old);
        }
        admitted.finish();
        Ok(raw)
    }
}

fn checkpoint_bytes<const N: usize>(branches: [Option<(&FoldLayout, &FoldBranch)>; N]) -> u128 {
    let mut total = 0;
    for (pos, branch) in branches.iter().enumerate() {
        let Some((layout, branch)) = branch else { continue };
        let earlier = || branches[..pos].iter().flatten();
        if !earlier().any(|(other, _)| other.source.identity() == layout.source.identity()) {
            total += layout.retained_bytes();
        }
        if earlier().any(|(_, other)| other.identity() == branch.identity()) {
            continue;
        }
        let entries = branch.get();
        total += branch_directory_bytes(entries.capacity());
        for (index, (column, entry)) in layout.source.get().iter().zip(entries).enumerate() {
            total += ColumnFold::<()>::heap_bytes(column.dtype, column.op);
            if let Some(text) = &entry.text {
                let reused = earlier().any(|(_, other)| {
                    other.get().get(index).and_then(|entry| entry.text.as_ref())
                        .is_some_and(|other| text.identity() == other.identity())
                });
                if !reused {
                    total += text.retained_bytes();
                }
            }
        }
    }
    total
}

fn branch_directory_bytes(capacity: usize) -> u128 {
    capacity as u128 * size_of::<BranchEntry>() as u128
        + share_bytes::<Vec<BranchEntry>>() as u128
}

fn reserve_branch(
    width: usize,
    scope: &mut volas_core::BudgetScope<'_>,
) -> Result<Vec<BranchEntry>> {
    scope.charge_persistent(width, branch_directory_bytes(width), "fold checkpoint state")?;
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
        let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
        let layout = FoldLayout::new_in_budget(
            &rows, |_| CombineOp::Sum, ReductionOptions::default(), &mut budget,
        ).unwrap();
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
