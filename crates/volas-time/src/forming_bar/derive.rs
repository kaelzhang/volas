//! Derivations of independently budgeted forming periods.

use std::collections::HashMap;

use volas_core::budget::{LeaseBag, MemoryBudget};
use volas_core::{DataFrame, IndexKind, InstantNs, Result, SliceMode};

use crate::agg::AggSpec;
use crate::error::TimeError;
use crate::fold_plan::slice_rows_admitted_funded;
use crate::time_frame::{period_key, TimeFrame};

use super::validate::{check_labels, validate_open_bars_input, validate_seeded_grid_input};
use super::{FormingBar, FormingEdit, FormingState, RunningAggregate};

impl FormingBar {
    pub(super) fn from_state(
        time_frame: TimeFrame,
        spec: AggSpec,
        state: FormingState,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let spec = spec.admitted_on(budget)?;
        let mut next = Self::from_admitted(time_frame, spec, state);
        next.leases = next.admit_on(budget)?;
        Ok(next)
    }

    /// Clone the current period on the serving budget, sharing backing storage.
    pub fn try_clone(&self, budget: &mut MemoryBudget) -> Result<Self> {
        self.try_clone_funded(budget)
    }

    pub(crate) fn try_clone_funded(&self, budget: &MemoryBudget) -> Result<Self> {
        let state = self.state.try_clone_funded(budget)?;
        Self::from_state(self.time_frame, self.spec.clone(), state, budget)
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
        let mut bars = bars;
        bars.admit_on(budget, "forming bar")?;
        let aggregate = RunningAggregate::new_funded(&bars, &spec, tf, &tz, None, budget)?;
        Self::from_state(tf, spec, FormingState::open(bars, key, Some(aggregate)), budget)
            .map_err(Into::into)
    }

    pub(crate) fn from_admitted(time_frame: TimeFrame, spec: AggSpec, state: FormingState) -> Self {
        Self {
            time_frame,
            spec,
            state,
            leases: LeaseBag::empty(),
        }
    }

    /// Seed the open period from the last row of a display frame on the grid.
    #[doc(hidden)]
    pub fn seeded(
        time_frame: TimeFrame,
        spec: AggSpec,
        frame: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, TimeError> {
        Self::seed_from_display(time_frame, spec, frame, budget, |data, budget| {
            data.try_clone_funded(budget)
        })
    }

    fn seed_from_display(
        tf: TimeFrame,
        spec: AggSpec,
        data: &DataFrame,
        budget: &MemoryBudget,
        empty_seed: impl FnOnce(&DataFrame, &MemoryBudget) -> Result<DataFrame>,
    ) -> std::result::Result<Self, TimeError> {
        let (tz, labels) = validate_seeded_grid_input(data, &spec)?;
        let state = match check_labels(tf, tz, labels)? {
            None => FormingState::EmptySeed(empty_seed(data, budget)?),
            Some(key) => {
                let end = data.height();
                let bars = slice_rows_admitted_funded(
                    data,
                    end - 1,
                    end,
                    SliceMode::LiveAppend,
                    budget,
                    "forming bar state",
                )?;
                FormingState::open(bars, key, None)
            }
        };
        Self::from_state(tf, spec, state, budget).map_err(Into::into)
    }

    /// Re-seed over derived data and keep compatible raw dtypes for an empty schema.
    #[doc(hidden)]
    pub fn reseeded(
        &self,
        data: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, TimeError> {
        let mut spec = self.spec.clone();
        spec.retain_columns(data);
        Self::seed_from_display(self.time_frame, spec, data, budget, |empty, budget| {
            self.empty_seed_for(empty, budget)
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
    #[doc(hidden)]
    pub fn projected(
        &self,
        data: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, TimeError> {
        let mut spec = self.spec.clone();
        spec.retain_columns(data);
        let row = data
            .height()
            .checked_sub(1)
            .map(|last| {
                slice_rows_admitted_funded(
                    data,
                    last,
                    last + 1,
                    SliceMode::ReadOnly,
                    budget,
                    "forming bar state",
                )
            })
            .transpose()?;
        let empty_next = (data.height() == 0).then_some(data);
        let mut projected = self.try_clone_funded(budget)?;
        projected.spec = spec.admitted_on(budget)?;
        projected
            .prepare_funded(
                FormingEdit::Follow {
                    before: row.as_ref(),
                    after: row.as_ref(),
                    empty_next,
                },
                |_, _| Ok(()),
                budget,
            )?
            .land();
        Ok(projected)
    }

    /// Rename data columns and aggregator overrides by `mapping`.
    #[doc(hidden)]
    pub fn renamed(
        &self,
        mapping: &HashMap<String, String>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let (state, spec) = match &self.state {
            FormingState::Unseeded => {
                let (before, after): (Vec<String>, Vec<String>) = self
                    .spec
                    .override_names()
                    .filter_map(|old| {
                        mapping
                            .get(old)
                            .filter(|new| new.as_str() != old)
                            .map(|new| (old.to_owned(), new.clone()))
                    })
                    .unzip();
                let spec = if before.is_empty() {
                    self.spec.clone()
                } else {
                    self.spec.renamed(&before, &after)
                };
                (FormingState::Unseeded, spec)
            }
            FormingState::EmptySeed(raw) => {
                let renamed = raw.rename_funded(mapping, budget)?;
                let spec = self.spec.renamed(raw.names(), renamed.names());
                (FormingState::EmptySeed(renamed), spec)
            }
            FormingState::Open { bars, key, .. } => {
                let renamed = bars.rename_funded(mapping, budget)?;
                let spec = self.spec.renamed(bars.names(), renamed.names());
                (FormingState::open(renamed, *key, None), spec)
            }
        };
        Self::from_state(self.time_frame, spec, state, budget)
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
        let state = match &self.state {
            FormingState::Unseeded => Some(FormingState::Unseeded),
            FormingState::EmptySeed(seed) => Some(FormingState::EmptySeed(rezone(seed, budget)?)),
            FormingState::Open { bars, .. } => {
                let Some(key) = labels.last().copied().map(InstantNs) else {
                    return Ok(None);
                };
                let moved = rezone(bars, budget)?;
                let IndexKind::Datetime(ts, _) = moved.index().kind() else {
                    return Ok(None);
                };
                if !ts.iter().all(|&t| cursor.period_start(t).ok() == Some(key.0)) {
                    return Ok(None);
                }
                validate_open_bars_input(&moved, &self.spec)?;
                Some(FormingState::open(moved, key, None))
            }
        };
        let Some(state) = state else {
            return Ok(None);
        };
        Self::from_state(self.time_frame, self.spec.clone(), state, budget)
            .map(Some)
            .map_err(Into::into)
    }
}
