//! Single aggregate root for a forming (still-open) OHLCV period: owns the
//! open period's fine bars, running checkpoint and fold layout, period key,
//! and two-phase serialization admission.

use volas_core::materialization::MemoryReservation;
#[cfg(test)]
use volas_core::Index;
use volas_core::{
    Column, DType, DataFrame, MemoryBudget, Result, Tz, VolasError,
};

use crate::agg::AggSpec;
use crate::time_frame::{require_datetime, TimeFrame};

/// Outcome of folding a single fine bar into a [`FormingBar`].
#[derive(Clone, Debug)]
pub enum FoldOutcome {
    /// A same-period append or resend updates the last coarse row. The first
    /// fine bar on an empty seed publishes the first coarse row with
    /// `replaced_last_fine: false`.
    Updated {
        row: DataFrame,
        replaced_last_fine: bool,
    },
    /// Cross-period rollover: closes the previous period and emits the first
    /// row of the new period.
    RolledOver { closed_key: i64, new_row: DataFrame },
}

/// Borrowed snapshot of a [`FormingBar`]'s persisted state for serialization.
pub struct FormingBarSnapshot<'a> {
    pub time_frame: TimeFrame,
    pub spec: &'a AggSpec,
    pub open_bars: Option<&'a DataFrame>,
    pub empty_raw_seed: Option<&'a DataFrame>,
}

/// Unmaterialized open-period metadata validated before allocating buffers.
pub struct RestoredOpenMeta<'a> {
    pub spec: &'a AggSpec,
    pub data_names: &'a [String],
    pub data_dtypes: &'a [DType],
    pub main_tz: &'a Tz,
    pub time_frame: TimeFrame,
    pub forming_key: Option<i64>,
    pub open_names: &'a [String],
    pub open_dtypes: &'a [DType],
    pub open_tz: Option<&'a Tz>,
}

mod aggregate;
mod derive;
mod follow;
mod validate;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_batch;
#[cfg(test)]
mod tests_budget;
#[cfg(test)]
mod tests_validation;

pub(crate) use aggregate::{
    clone_frame, materialize_new_period, CheckpointLanding, RunningAggregate, RunningAggregatePlan, TimedBar,
};
use validate::validate_open_bars_input;

#[allow(clippy::large_enum_variant)]
pub(super) enum FormingState {
    Unseeded,
    EmptySeed(DataFrame),
    Open {
        bars: DataFrame,
        key: i64,
        aggregate: Option<RunningAggregate>,
    },
}

impl FormingState {
    pub(super) fn rows(&self) -> usize {
        match self {
            FormingState::Open { bars, .. } => bars.height(),
            _ => 0,
        }
    }

    fn storage(&self) -> (Option<&DataFrame>, Option<&RunningAggregate>) {
        match self {
            Self::Unseeded => (None, None),
            Self::EmptySeed(seed) => (Some(seed), None),
            Self::Open { bars, aggregate, .. } => (Some(bars), aggregate.as_ref()),
        }
    }

    /// Count each backing allocation across the original, a possible draft,
    /// and the coarse rows that are still needed by the caller.
    pub(super) fn allocation_bytes<'a>(
        &'a self,
        next: Option<&'a Self>,
        output: impl IntoIterator<Item = &'a DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<u128> {
        Self::measure_storage(self.storage(), next.map_or((None, None), Self::storage), output, budget)
    }

    fn measure_storage<'a>(
        (old_bars, old_agg): (Option<&'a DataFrame>, Option<&'a RunningAggregate>),
        (next_bars, next_agg): (Option<&'a DataFrame>, Option<&'a RunningAggregate>),
        output: impl IntoIterator<Item = &'a DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<u128> {
        let frames = old_bars.into_iter().chain(next_bars)
            .chain(old_agg.map(RunningAggregate::current))
            .chain(next_agg.map(RunningAggregate::current))
            .chain(output);
        Ok(DataFrame::allocated_union_bytes_in_budget(frames, budget)?
            + old_agg.or(next_agg).map_or(0, |agg| agg.state_bytes(old_agg.and(next_agg))))
    }

    fn refold_bytes(
        &self,
        next: &RunningAggregate,
        row: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<(u128, u128)> {
        let old = self.storage();
        let retained = Self::measure_storage((old.0, Some(next)), (None, None), None, budget)?;
        let peak = Self::measure_storage(old, (None, Some(next)), Some(row), budget)?;
        Ok((retained, peak))
    }

    fn column_directory_bytes(&self) -> u128 {
        match self {
            Self::Unseeded => 0,
            Self::EmptySeed(seed) => seed.column_directory_bytes(),
            Self::Open { bars, aggregate, .. } => bars.column_directory_bytes()
                + aggregate.as_ref().map_or(0, |aggregate| aggregate.current().column_directory_bytes()),
        }
    }

    pub(super) fn try_stage(&self, budget: &mut volas_core::BudgetScope<'_>) -> Result<Self> {
        Ok(match self {
            Self::Unseeded => Self::Unseeded,
            Self::EmptySeed(frame) => Self::EmptySeed(clone_frame(frame, budget, "frame columns")?),
            Self::Open { bars, key, aggregate } => Self::Open {
                bars: clone_frame(bars, budget, "frame columns")?,
                key: *key,
                aggregate: aggregate.as_ref().map(|agg| agg.try_stage(budget)).transpose()?,
            },
        })
    }

}

/// Single aggregate root for a live forming OHLCV period.
///
/// Owns the target [`TimeFrame`], per-column [`AggSpec`], and a closed
/// three-state lifecycle (`Unseeded`, `EmptySeed`, or `Open` with fine bars,
/// period key and running aggregate checkpoint).
pub struct FormingBar {
    time_frame: TimeFrame,
    spec: AggSpec,
    state: FormingState,
    reservation: MemoryReservation,
}

impl FormingBar {
    /// Fold fine bar `bar[row]` into this forming period (updating in place or
    /// rolling over to a later period). An empty seed publishes its first coarse
    /// row as [`FoldOutcome::Updated`] with `replaced_last_fine: false`. Admits the updated capacity-based
    /// retained reservation on `budget` before publishing (refunding released
    /// bytes on rollover). On any error, `self` and `budget` are unchanged.
    ///
    /// # Errors
    /// Returns an error on out-of-bounds row, schema/order mismatch, overflow, or budget refusal.
    pub fn fold_bar(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<FoldOutcome> {
        self.fold_bar_checked(bar, row, budget, &mut |_, _| Ok(()))
    }

    pub(crate) fn fold_bar_checked(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.fold_single(bar, row, None, false, budget, check_i64)
    }

    /// Roll over to a later period starting with `bar[row]`, returning the new coarse row.
    /// An empty seed opens its first period and returns its first coarse row.
    /// Admits the new period's capacity-based retained reservation before publishing.
    ///
    /// # Errors
    /// Returns an error if the bar does not open a later period, its schema is incompatible,
    /// or the budget refuses growth.
    pub fn rollover(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        Ok(match self.fold_single(bar, row, None, true, budget, &mut |_, _| Ok(()))? {
            FoldOutcome::Updated { row, .. } => row,
            FoldOutcome::RolledOver { new_row, .. } => new_row,
        })
    }

    /// Bytes currently reserved by this forming bar on its budget ledger.
    ///
    /// A default or untracked Core reservation has no funded bytes. Attaching
    /// credit requires the serving reservation settlement.
    ///
    /// ```compile_fail
    /// use volas_core::materialization::{MemoryReservation, ReservationCommit};
    /// use volas_core::MemoryBudget;
    ///
    /// let mut budget = MemoryBudget::host_default();
    /// let mut reservation = MemoryReservation::default();
    /// let stage = reservation.stage_growth(&mut budget, 1, 0, "forming bar").unwrap();
    /// let forged = ReservationCommit { reservation: &mut reservation, stage, final_bytes: 8 };
    /// forged.publish();
    /// ```
    #[doc(hidden)]
    pub fn reservation_bytes(&self) -> u128 {
        self.reservation.bytes()
    }

    pub(crate) fn adopt_reservation(&mut self, reservation: MemoryReservation) {
        self.reservation = reservation;
    }

    /// Measured retained allocated bytes of the open forming period (fine bars and
    /// running aggregate), or the empty schema seed when unopen.
    #[doc(hidden)]
    pub fn retained_bytes_in_budget(&self, budget: &mut MemoryBudget) -> Result<u128> {
        self.state.allocation_bytes(None, None, budget)
    }

    pub(crate) fn state(&self) -> &FormingState {
        &self.state
    }

    pub(crate) fn measure_with_closed(
        &self,
        closed: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<u128> {
        self.state.allocation_bytes(None, closed, budget)
    }

    /// Re-aggregate the open period's fine bars from scratch within `budget`.
    /// Resizes this forming bar's reservation on `budget` before publishing.
    ///
    /// # Errors
    /// Returns an error if no period is open, aggregation fails, or `budget` refuses allocation.
    pub fn refold(&mut self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let FormingState::Open { bars, aggregate, .. } = &self.state else {
            return Err(VolasError::Value("cumulation period has no bars".into()));
        };
        let rows = bars.height();
        let mut scope = budget.scope();
        let (next_agg, row, after, peak) = (|scope: &mut volas_core::BudgetScope<'_>| {
            if !self.reservation.is_tracked_by(scope) {
                let resident = self.state.allocation_bytes(None, None, scope)?;
                scope.charge_persistent(rows, resident, "forming bar")?;
            }
            let next = RunningAggregate::new_in_budget(
                bars, &self.spec, self.time_frame, &bars.index().tz(),
                aggregate.as_ref().map(RunningAggregate::layout), None, scope,
            )?;
            let row = clone_frame(next.current(), scope, "frame columns")?;
            let (after, peak) = self.state.refold_bytes(&next, &row, scope)?;
            Ok::<_, VolasError>((next, row, after, peak))
        })(&mut scope)?;
        self.reservation.publish_from_scope(
            scope, rows, peak, after, "forming bar", |_| Ok::<_, VolasError>(()),
        )?;
        let FormingState::Open { aggregate, .. } = &mut self.state else {
            unreachable!("refold requires an open period");
        };
        *aggregate = Some(next_agg);
        Ok(row)
    }

    /// Target [`TimeFrame`] for this forming bar.
    pub fn time_frame(&self) -> TimeFrame { self.time_frame }

    /// Per-column [`AggSpec`] used to fold bars into this period.
    pub fn spec(&self) -> &AggSpec { &self.spec }

    /// Grid start timestamp (UTC epoch nanoseconds) of the open period, if any.
    pub fn open_key(&self) -> Option<i64> {
        match &self.state { FormingState::Open { key, .. } => Some(*key), _ => None }
    }

    /// Latest fine-bar timestamp (UTC epoch nanoseconds) folded into the open period, if any.
    pub fn last_ts(&self) -> Option<i64> { self.bars().and_then(|bars| last_timestamp(bars).ok()) }

    /// Retained fine bars belonging to the currently open period, if any.
    pub fn bars(&self) -> Option<&DataFrame> {
        match &self.state { FormingState::Open { bars, .. } => Some(bars), _ => None }
    }

    #[doc(hidden)] pub fn empty_raw_seed(&self) -> Option<&DataFrame> {
        match &self.state { FormingState::EmptySeed(seed) => Some(seed), _ => None }
    }

    #[doc(hidden)] pub fn raw_bars_or_seed(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::Open { bars, .. } => Some(bars),
            FormingState::EmptySeed(seed) => Some(seed),
            FormingState::Unseeded => None,
        }
    }

    /// Return a borrowed snapshot of the persisted state for serialization.
    #[doc(hidden)] pub fn snapshot(&self) -> FormingBarSnapshot<'_> {
        FormingBarSnapshot {
            time_frame: self.time_frame,
            spec: &self.spec,
            open_bars: self.bars(),
            empty_raw_seed: self.empty_raw_seed(),
        }
    }

    /// Type an empty display frame's columns to their aggregate result dtypes up front
    /// while preserving the raw input dtypes in `empty_raw_seed`.
    #[doc(hidden)] pub fn type_empty_display(&self, frame: &mut DataFrame) -> Result<()> {
        if let FormingState::EmptySeed(seed) = &self.state {
            for (name, raw) in seed.names().iter().zip(seed.columns()) {
                let result = self.spec.result_dtype(name, raw.dtype());
                if result != raw.dtype() {
                    frame.set_column(name, Column::na_of(result, 0)?)?;
                }
            }
        }
        Ok(())
    }

    /// Compare effective aggregators against `spec` for the given data column `names`.
    #[doc(hidden)] pub fn same_cumulators(&self, spec: &AggSpec, names: &[String]) -> bool {
        self.spec.equivalent_for(spec, names)
    }

}

pub(super) fn open_bar_timestamps(bars: &DataFrame) -> Result<(&[i64], &Tz)> {
    let (ts, tz) = require_datetime(bars.index(), false, "an open period needs a DatetimeIndex")?;
    if ts.is_empty() {
        return Err(VolasError::Value("an open period needs at least one bar".into()));
    }
    Ok((ts, tz))
}

fn last_timestamp(bars: &DataFrame) -> Result<i64> {
    let (ts, _) = open_bar_timestamps(bars)?;
    Ok(ts[ts.len() - 1])
}

fn defer_non_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error @ VolasError::Memory(_)) => Err(error),
        Err(_) => Ok(None),
    }
}

pub(super) fn check_tz_awareness(bar_tz: &Tz, target_tz: &Tz) -> Result<()> {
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

pub(super) fn check_row_i64(
    row: &DataFrame,
    check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
) -> Result<()> {
    for (name, col) in row.names().iter().zip(row.columns()) {
        crate::fold_plan::check_column_i64(name, col, check_i64)?;
    }
    Ok(())
}
