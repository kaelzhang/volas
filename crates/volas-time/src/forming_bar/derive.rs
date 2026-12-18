//! Derivations of independently budgeted forming periods.

use std::collections::HashMap;

use volas_core::{DataFrame, IndexKind, InstantNs, MemoryBudget, Result, SliceMode};

use crate::agg::AggSpec;
use crate::error::TimeError;
use crate::time_frame::{period_key, TimeFrame};

use super::validate::{check_labels, validate_open_bars_input, validate_seeded_grid_input};
use super::{FormingBar, FormingEdit, FormingState, RunningAggregate};

impl FormingBar {
    fn from_state(
        time_frame: TimeFrame,
        spec: AggSpec,
        state: FormingState,
        mut scope: volas_core::BudgetScope<'_>,
    ) -> Result<Self> {
        let spec = spec.admitted_in(&mut scope)?;
        let next = Self::from_admitted(time_frame, spec, state);
        next.admit_in(&mut scope)?;
        scope.commit();
        Ok(next)
    }

    /// Clone the current period on the serving budget, sharing backing storage.
    pub fn try_clone(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let state = self.state.try_clone_in(&mut scope)?;
        Self::from_state(self.time_frame, self.spec.clone(), state, scope)
    }

    /// Construct the open period from its fine rows.
    pub fn from_bars(
        bars: DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, TimeError> {
        let tz = validate_open_bars_input(&bars, &spec)?;
        let key = period_key(&bars, tf, &tz)?;
        let mut scope = budget.scope();
        bars.admit_storage_in(&mut scope)?;
        let aggregate = RunningAggregate::new_in_budget(&bars, &spec, tf, &tz, None, &mut scope)?;
        Self::from_state(tf, spec, FormingState::open(bars, key, Some(aggregate)), scope)
            .map_err(Into::into)
    }

    pub(crate) fn from_admitted(time_frame: TimeFrame, spec: AggSpec, state: FormingState) -> Self {
        Self { time_frame, spec, state }
    }

    /// Seed the open period from the last row of a display frame on the grid.
    #[doc(hidden)]
    pub fn seeded(
        time_frame: TimeFrame,
        spec: AggSpec,
        frame: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, TimeError> {
        Self::seed_from_display(time_frame, spec, frame, budget, |data, scope| data.try_clone_in_budget(scope))
    }

    fn seed_from_display(
        tf: TimeFrame,
        spec: AggSpec,
        data: &DataFrame,
        budget: &mut MemoryBudget,
        empty_seed: impl FnOnce(&DataFrame, &mut volas_core::BudgetScope<'_>) -> Result<DataFrame>,
    ) -> std::result::Result<Self, TimeError> {
        let (tz, labels) = validate_seeded_grid_input(data, &spec)?;
        let mut scope = budget.scope();
        let state = match check_labels(tf, tz, labels)? {
            None => FormingState::EmptySeed(empty_seed(data, &mut scope)?),
            Some(key) => {
                let end = data.height();
                let bars = data.slice_rows_in_budget(end - 1, end, SliceMode::LiveAppend, &mut scope)?;
                FormingState::open(bars, key, None)
            }
        };
        Self::from_state(tf, spec, state, scope).map_err(Into::into)
    }

    /// Re-seed over derived data and keep compatible raw dtypes for an empty schema.
    #[doc(hidden)]
    pub fn reseeded(&self, data: &DataFrame, budget: &mut MemoryBudget) -> std::result::Result<Self, TimeError> {
        let mut spec = self.spec.clone();
        spec.retain_columns(data);
        Self::seed_from_display(self.time_frame, spec, data, budget, |empty, scope| {
            self.empty_seed_for(empty, scope)
        })
    }

    /// Re-seed over derived data when its index is strictly chronological.
    #[doc(hidden)]
    pub fn relabelled(
        &self,
        data: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Option<Self>, TimeError> {
        if data.index().is_strict_datetime() {
            self.reseeded(data, budget).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Project this forming bar onto `data` (a column projection of its frame's data
    /// columns), bringing the open period's bars in line within `budget`.
    #[doc(hidden)] pub fn projected(&self, data: &DataFrame, budget: &mut MemoryBudget) -> std::result::Result<Self, TimeError> {
        let mut spec = self.spec.clone();
        spec.retain_columns(data);
        let mut scope = budget.scope();
        let row = data.height().checked_sub(1)
            .map(|last| data.slice_rows_in_budget(last, last + 1, SliceMode::ReadOnly, &mut scope))
            .transpose()?;
        let empty_next = (data.height() == 0).then_some(data);
        let mut projected = self.try_clone(&mut scope)?;
        projected.spec = spec.admitted_in(&mut scope)?;
        projected.prepare(
            FormingEdit::Follow { before: row.as_ref(), after: row.as_ref(), empty_next },
            |_, _| Ok(()), &mut scope,
        )?.land();
        scope.commit();
        Ok(projected)
    }

    /// Rename data columns and aggregator overrides by `mapping`.
    #[doc(hidden)]
    pub fn renamed(
        &self,
        mapping: &HashMap<String, String>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        let (state, spec) = match &self.state {
            FormingState::Unseeded => (FormingState::Unseeded, self.spec.clone()),
            FormingState::EmptySeed(raw) => {
                let renamed = raw.rename_in_budget(mapping, &mut scope)?;
                let spec = self.spec.renamed(raw.names(), renamed.names());
                (FormingState::EmptySeed(renamed), spec)
            }
            FormingState::Open { bars, key, .. } => {
                let renamed = bars.rename_in_budget(mapping, &mut scope)?;
                let spec = self.spec.renamed(bars.names(), renamed.names());
                (FormingState::open(renamed, *key, None), spec)
            }
        };
        Self::from_state(self.time_frame, spec, state, scope)
    }

    /// Move the open period's bars and empty seed into `data`'s timezone using `rezone`
    /// within `budget`, reserving the resulting forming bar's retained bytes on `budget`.
    /// Returns `Ok(None)` if any label of `data` or any open bar falls off the target grid.
    #[doc(hidden)]
    pub fn rezoned(
        &self,
        data: &DataFrame,
        budget: &mut MemoryBudget,
        rezone: impl Fn(&DataFrame, &mut MemoryBudget) -> Result<DataFrame>,
    ) -> std::result::Result<Option<Self>, TimeError> {
        let IndexKind::Datetime(labels, tz) = data.index().kind() else {
            return Ok(None);
        };
        let mut cursor = self.time_frame.period_cursor(tz);
        if !labels
            .iter()
            .all(|&ns| cursor.period_start(ns).is_ok_and(|p| p == ns))
        {
            return Ok(None);
        }
        let mut scope = budget.scope();
        let state = (|scope: &mut volas_core::BudgetScope<'_>| -> std::result::Result<Option<FormingState>, TimeError> {
            match &self.state {
                FormingState::Unseeded => Ok(Some(FormingState::Unseeded)),
                FormingState::EmptySeed(seed) => {
                    Ok(Some(FormingState::EmptySeed(rezone(seed, scope)?)))
                }
                FormingState::Open { bars, .. } => {
                    let Some(key) = labels.last().copied().map(InstantNs) else {
                        return Ok(None);
                    };
                    let moved = rezone(bars, scope)?;
                    let IndexKind::Datetime(ts, _) = moved.index().kind() else {
                        return Ok(None);
                    };
                    if !ts.iter().all(|&t| cursor.period_start(t).ok() == Some(key.0)) {
                        return Ok(None);
                    }
                    validate_open_bars_input(&moved, &self.spec)?;
                    Ok(Some(FormingState::open(moved, key, None)))
                }
            }
        })(&mut scope)?;
        let Some(state) = state else {
            return Ok(None);
        };
        Self::from_state(self.time_frame, self.spec.clone(), state, scope).map(Some).map_err(Into::into)
    }
}
