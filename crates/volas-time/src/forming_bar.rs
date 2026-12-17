//! The period grid, fine rows and running fold of a live coarse row.

use volas_core::{Column, DataFrame, MemoryBudget, Result, Tz, VolasError};

use crate::agg::AggSpec;
use crate::time_frame::{require_datetime, TimeFrame};

/// Outcome of folding one fine bar.
#[derive(Clone, Debug)]
pub enum FoldOutcome {
    /// The first coarse row, or an update to the current coarse row.
    Updated { row: DataFrame, replaced_last_fine: bool },
    /// The fine bar opened a later period.
    RolledOver { closed_key: i64, new_row: DataFrame },
}

mod aggregate;
mod derive;
mod follow;
mod record;
mod transition;
mod validate;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_validation;

pub use transition::{FormingEdit, FormingTransition};

pub(crate) use aggregate::{RunningAggregate, RunningAggregatePlan};
use validate::validate_open_bars_input;

#[allow(clippy::large_enum_variant)]
pub(crate) enum FormingState {
    Unseeded,
    EmptySeed(DataFrame),
    Open {
        bars: DataFrame,
        key: i64,
        aggregate: Option<RunningAggregate>,
    },
}

impl FormingState {
    fn admit_in(&self, scope: &mut volas_core::BudgetScope<'_>) -> Result<()> {
        match self {
            Self::Unseeded => Ok(()),
            Self::EmptySeed(seed) => seed.admit_storage_in(scope),
            Self::Open { bars, aggregate, .. } => {
                bars.admit_storage_in(scope)?;
                if let Some(aggregate) = aggregate {
                    aggregate.admit_in(scope)?;
                }
                Ok(())
            }
        }
    }

    fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        Ok(match self {
            Self::Unseeded => Self::Unseeded,
            Self::EmptySeed(seed) => Self::EmptySeed(seed.try_clone_in_budget(budget)?),
            Self::Open { bars, key, aggregate } => Self::Open {
                bars: bars.try_clone_in_budget(budget)?,
                key: *key,
                aggregate: aggregate.as_ref().map(|agg| agg.try_clone_in(budget)).transpose()?,
            },
        })
    }
}

/// The target interval, aggregation assignments and retained fine rows.
pub struct FormingBar {
    time_frame: TimeFrame,
    spec: AggSpec,
    state: FormingState,
}

impl FormingBar {
    pub(crate) fn admit_in(&self, scope: &mut volas_core::BudgetScope<'_>) -> Result<()> {
        self.spec.admit_in(scope)?;
        self.state.admit_in(scope)
    }

    /// Fold a fine row. The returned coarse row's allocations stay charged
    /// while any of its views hold them. Shared allocations count once.
    pub fn fold_bar(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<FoldOutcome> {
        self.fold_bar_checked(bar, row, budget, &mut |_, _| Ok(()))
    }

    /// Fold a fine row that starts a later period, or opens an empty seed.
    /// The result's storage stays charged through its last view.
    pub fn rollover(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        Ok(match self.fold_one(bar, row, true, budget, &mut |_, _| Ok(()))? {
            FoldOutcome::Updated { row, .. } => row,
            FoldOutcome::RolledOver { new_row, .. } => new_row,
        })
    }

    /// Rebuild the open aggregate and return an allocation-owned snapshot.
    pub fn refold(&mut self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let transition = self.prepare(FormingEdit::Refold, |_, _| Ok(()), &mut scope)?;
        let row = transition.land_with_rows().expect("refold emits one row");
        scope.commit();
        Ok(row)
    }

    /// Target sampling period.
    pub fn time_frame(&self) -> TimeFrame { self.time_frame }

    /// Per-column aggregation assignments.
    pub fn spec(&self) -> &AggSpec { &self.spec }

    /// UTC nanosecond grid start of the open period.
    pub fn open_key(&self) -> Option<i64> {
        match &self.state { FormingState::Open { key, .. } => Some(*key), _ => None }
    }

    /// Latest retained fine timestamp.
    pub fn last_ts(&self) -> Option<i64> { self.bars().and_then(|bars| last_timestamp(bars).ok()) }

    /// Fine rows of the open period.
    pub fn bars(&self) -> Option<&DataFrame> {
        match &self.state { FormingState::Open { bars, .. } => Some(bars), _ => None }
    }

    #[doc(hidden)]
    pub fn empty_raw_seed(&self) -> Option<&DataFrame> {
        match &self.state { FormingState::EmptySeed(seed) => Some(seed), _ => None }
    }

    #[doc(hidden)]
    pub fn raw_bars_or_seed(&self) -> Option<&DataFrame> {
        self.bars().or_else(|| self.empty_raw_seed())
    }

    /// Set the result types of an empty display from its raw input schema.
    #[doc(hidden)]
    pub fn type_empty_display(&self, frame: &mut DataFrame) -> Result<()> {
        if let Some(seed) = self.empty_raw_seed() {
            let mut next = frame.try_clone()?;
            for (name, raw) in seed.names().iter().zip(seed.columns()) {
                let result = self.spec.result_dtype(name, raw.dtype());
                if result != raw.dtype() {
                    next.set_column(name, Column::na_of(result, 0)?)?;
                }
            }
            *frame = next;
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn same_cumulators(&self, spec: &AggSpec, names: &[String]) -> bool {
        self.spec.equivalent_for(spec, names)
    }

    pub(crate) fn current_row(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::Open { aggregate, .. } => aggregate.as_ref().map(RunningAggregate::current),
            _ => None,
        }
    }
}

fn last_timestamp(bars: &DataFrame) -> Result<i64> {
    let (ts, _) = require_datetime(bars.index(), true, "an open period needs a DatetimeIndex")?;
    ts.last().copied().ok_or_else(|| VolasError::Value("an open period needs at least one bar".into()))
}

fn defer_non_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error @ VolasError::Memory(_)) => Err(error),
        Err(_) => Ok(None),
    }
}

fn check_tz_awareness(bar_tz: &Tz, target_tz: &Tz) -> Result<()> {
    if bar_tz.is_aware() != target_tz.is_aware() {
        let (bar_kind, frame_kind) = if bar_tz.is_aware() {
            ("tz-aware", "tz-naive")
        } else {
            ("tz-naive", "tz-aware")
        };
        return Err(VolasError::Value(format!(
            "cannot append a {bar_kind} bar to a {frame_kind} period-aggregated DataFrame"
        )));
    }
    Ok(())
}
