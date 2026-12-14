//! Single aggregate root for a forming (still-open) OHLCV period: owns the
//! open period's fine bars, running aggregate checkpoint, cached fold layout,
//! open period key, and two-phase serialization admission.

use volas_core::materialization::MemoryReservation;
use volas_core::{
    Column, DType, DataFrame, Index, IndexKind, MemoryBudget, Result, Tz, VolasError,
};

use crate::agg::AggSpec;
use crate::fold_input::FoldLayout;
use crate::time_frame::{period_key, TimeFrame};

/// Outcome of folding a single fine bar into a [`FormingBar`].
#[derive(Clone, Debug)]
pub enum FoldOutcome {
    /// Same-period append or re-sent revision: updates the target coarse
    /// frame's last row.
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
mod tests_budget;
#[cfg(test)]
mod tests_validation;

pub(crate) use aggregate::{
    materialize_new_period, FoldAccount, RowLanding, RunningAggregate, RunningAggregatePlan, TimedBar,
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
        layout: Option<FoldLayout>,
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

    pub(super) fn retained_bytes(&self) -> u128 {
        self.retained_with_closed(None)
    }

    fn retained_with_closed(&self, closed: Option<&DataFrame>) -> u128 {
        let (bars, aggregate) = self.storage();
        let frames = bars.into_iter().chain(aggregate.map(RunningAggregate::current)).chain(closed);
        DataFrame::allocated_union_bytes(frames) + aggregate.map_or(0, |agg| agg.state_bytes(None))
    }

    pub(super) fn coexisting_bytes(&self, next: &Self, output: Option<&DataFrame>) -> u128 {
        let (old_bars, old_agg) = self.storage();
        let (next_bars, next_agg) = next.storage();
        let frames = old_bars.into_iter().chain(next_bars)
            .chain(old_agg.map(RunningAggregate::current))
            .chain(next_agg.map(RunningAggregate::current))
            .chain(output);
        DataFrame::allocated_union_bytes(frames)
            + old_agg.or(next_agg).map_or(0, |agg| agg.state_bytes(old_agg.and(next_agg)))
    }

    pub(super) fn try_stage(&self, budget: &mut volas_core::BudgetScope<'_>) -> Result<Self> {
        use aggregate::clone_frame_for_fold;
        Ok(match self {
            Self::Unseeded => Self::Unseeded,
            Self::EmptySeed(frame) => Self::EmptySeed(clone_frame_for_fold(frame, budget)?),
            Self::Open { bars, key, aggregate, layout } => Self::Open {
                bars: clone_frame_for_fold(bars, budget)?,
                key: *key,
                aggregate: aggregate.as_ref().map(|agg| agg.try_stage(budget)).transpose()?,
                layout: layout.clone(),
            },
        })
    }

}

/// Single aggregate root for a live forming OHLCV period.
///
/// Owns the target [`TimeFrame`], per-column [`AggSpec`], and a closed
/// three-state lifecycle (`Unseeded`, `EmptySeed`, or `Open` with fine bars,
/// period key, running aggregate checkpoint, and cached fold layout).
pub struct FormingBar {
    time_frame: TimeFrame,
    spec: AggSpec,
    state: FormingState,
    reservation: MemoryReservation,
}

impl FormingBar {
    /// Fold fine bar `bar[row]` into this forming period (updating in place or
    /// rolling over to a later period). Admits the updated capacity-based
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
    pub fn retained_bytes(&self) -> u128 {
        self.state.retained_bytes()
    }

    pub(crate) fn retained_with_closed(&self, closed: Option<&DataFrame>) -> u128 {
        self.state.retained_with_closed(closed)
    }

    /// Re-aggregate the open period's fine bars from scratch within `budget`.
    /// Resizes this forming bar's reservation on `budget` before publishing.
    ///
    /// # Errors
    /// Returns an error if no period is open, aggregation fails, or `budget` refuses allocation.
    pub fn refold(&mut self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let (next_key, next_agg, row, rows, after) = {
            let FormingState::Open { bars: open_bars, .. } = &self.state else {
                return Err(VolasError::Value("cumulation period has no bars".into()));
            };
            let tz = validate_open_bars_input(open_bars, &self.spec)?;
            let next_key = period_key(open_bars, self.time_frame, &tz)?;
            let (next_agg, row) = budget.transient(|scope| -> Result<_> {
                let next_agg = RunningAggregate::new_in_budget(open_bars, &self.spec, self.time_frame, &tz, scope)?;
                let row = next_agg.current().try_clone()?;
                Ok((next_agg, row))
            })?;
            let after = open_bars.allocated_bytes().saturating_add(next_agg.retained_bytes());
            (next_key, next_agg, row, open_bars.height(), after)
        };
        let old_aggregate = self.current_aggregate_bytes();
        self.reserve_state(budget, rows, after, after + old_aggregate)?;
        let FormingState::Open { key, aggregate, .. } = &mut self.state else {
            unreachable!("refold requires an open period");
        };
        *key = next_key;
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
    match bars.index().kind() {
        IndexKind::Datetime(ts, tz) if !ts.is_empty() => Ok((ts.as_slice(), tz)),
        IndexKind::Datetime(..) => Err(VolasError::Value(
            "an open period needs at least one bar".into(),
        )),
        _ => Err(VolasError::Value(
            "an open period needs a DatetimeIndex".into(),
        )),
    }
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

pub(super) fn datetime_index_slice(index: &Index) -> Option<(&Tz, &[i64])> {
    match (index.kind(), index.is_strict_datetime()) {
        (IndexKind::Datetime(labels, tz), true) => Some((tz, labels.as_slice())),
        _ => None,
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
        if let volas_core::column::fold::FoldValue::Number(volas_core::Scalar::I64(v)) =
            col.fold_value_at(0)
        {
            check_i64(name, v)?;
        }
    }
    Ok(())
}
