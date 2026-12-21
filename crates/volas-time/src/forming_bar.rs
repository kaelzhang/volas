//! The period grid, fine rows and running fold of a live coarse row.

use volas_core::budget::{BudgetArg, LeaseBag, MemoryBudget, OwnerDescriptor};
use volas_core::{DataFrame, InstantNs, Result, Tz, VolasError};

use crate::agg::{check_display_dtype, AggSpec};
use crate::error::TimeError;
use crate::time_frame::{period_key, require_datetime, TimeFrame};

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
pub(crate) use validate::validate_empty_append_funded;
use validate::{check_labels, validate_empty_raw_seed_input, validate_open_bars_input};

#[allow(clippy::large_enum_variant)]
pub(crate) enum FormingState {
    Unseeded,
    EmptySeed(DataFrame),
    Open {
        bars: DataFrame,
        key: InstantNs,
        aggregate: Option<RunningAggregate>,
    },
}

impl FormingState {
    pub(crate) fn open(
        bars: DataFrame,
        key: InstantNs,
        aggregate: Option<RunningAggregate>,
    ) -> FormingState {
        Self::Open {
            bars,
            key,
            aggregate,
        }
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        match self {
            Self::Unseeded => Ok(()),
            Self::EmptySeed(seed) => seed.collect_owners(out),
            Self::Open {
                bars, aggregate, ..
            } => {
                bars.collect_owners(out)?;
                if let Some(aggregate) = aggregate {
                    aggregate.collect_owners(out)?;
                }
                Ok(())
            }
        }
    }

    fn try_clone_funded(&self, budget: &MemoryBudget) -> Result<Self> {
        Ok(match self {
            Self::Unseeded => Self::Unseeded,
            Self::EmptySeed(seed) => Self::EmptySeed(seed.try_clone_funded(budget)?),
            Self::Open {
                bars,
                key,
                aggregate,
            } => Self::open(
                bars.try_clone_funded(budget)?,
                *key,
                aggregate
                    .as_ref()
                    .map(|agg| agg.try_clone_funded(budget))
                    .transpose()?,
            ),
        })
    }
}

/// The target interval, aggregation assignments and retained fine rows.
pub struct FormingBar {
    time_frame: TimeFrame,
    spec: AggSpec,
    state: FormingState,
    // Declared AFTER `spec` and `state` so backing storage drops before leases release.
    pub(super) leases: LeaseBag,
}

impl FormingBar {
    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.spec.collect_owners(out)?;
        self.state.collect_owners(out)
    }

    pub(crate) fn admit_on(&self, serving: &MemoryBudget) -> Result<LeaseBag> {
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        LeaseBag::admit_owners(owners, serving, "forming bar")
    }

    pub(crate) fn admit_and_attach(&mut self, serving: &MemoryBudget) -> Result<()> {
        let bag = self.admit_on(serving)?;
        self.leases.replace_for_ledger(serving.ledger_id(), bag)
    }

    /// Check whether this forming bar's grid can be cleanly coarsened to `target`.
    pub fn check_coarsen(&self, target: TimeFrame) -> std::result::Result<(), TimeError> {
        if !self.time_frame.can_coarsen(target) {
            return Err(TimeError::CoarsenIncompatible {
                from: self.time_frame,
                to: target,
            });
        }
        Ok(())
    }

    /// Validate this forming bar directly in memory against its host display `DataFrame`
    /// (grid alignment, schema, timezone, dtypes, and open-period key consistency).
    pub fn validate_against(&self, display: &DataFrame) -> std::result::Result<(), TimeError> {
        let (labels, display_tz) = require_datetime(
            display.index(),
            true,
            "forming bar display requires a DatetimeIndex",
        )?;
        let last_key = check_labels(self.time_frame, display_tz, labels)?;
        match &self.state {
            FormingState::Unseeded => {
                if last_key.is_some() {
                    return Err(TimeError::InvalidFormingBar(
                        "unseeded forming bar requires an empty display".into(),
                    ));
                }
                self.spec.check(display)?;
            }
            FormingState::EmptySeed(seed) => {
                check_raw_against_display(seed, display, display_tz, &self.spec)?;
                if last_key.is_some() {
                    return Err(TimeError::InvalidFormingBar(
                        "raw seed requires an empty display".into(),
                    ));
                }
                validate_empty_raw_seed_input(seed, &self.spec)?;
            }
            FormingState::Open { bars, key, .. } => {
                check_raw_against_display(bars, display, display_tz, &self.spec)?;
                validate_open_bars_input(bars, &self.spec)?;
                let computed_key = period_key(bars, self.time_frame, display_tz)?;
                if computed_key != *key || Some(computed_key) != last_key {
                    return Err(TimeError::InvalidFormingBar(
                        "fine rows do not match the last display period".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Fold a fine row. The returned coarse row's allocations stay charged
    /// while any of its views hold them. Shared allocations count once.
    pub fn fold_bar(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<FoldOutcome, TimeError> {
        let budget = budget.ar7_budget();
        self.fold_bar_checked(bar, row, &budget, &mut |_, _| Ok(()))
    }

    /// Fold a fine row that starts a later period, or opens an empty seed.
    /// The result's storage stays charged through its last view.
    pub fn rollover(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<DataFrame, TimeError> {
        let budget = budget.ar7_budget();
        Ok(match self.fold_one(bar, row, true, &budget, &mut |_, _| Ok(()))? {
            FoldOutcome::Updated { row, .. } => row,
            FoldOutcome::RolledOver { new_row, .. } => new_row,
        })
    }

    /// Rebuild the open aggregate and return an allocation-owned snapshot.
    pub fn refold(&mut self, budget: &mut impl BudgetArg) -> std::result::Result<DataFrame, TimeError> {
        let budget = budget.ar7_budget();
        let transition = self.prepare_funded(FormingEdit::Refold, |_, _| Ok(()), &budget)?;
        let row = transition.land_with_rows().expect("refold emits one row");
        Ok(row)
    }

    /// Target sampling period.
    pub fn time_frame(&self) -> TimeFrame {
        self.time_frame
    }

    /// Per-column aggregation assignments.
    pub fn spec(&self) -> &AggSpec {
        &self.spec
    }

    /// UTC nanosecond grid start of the open period.
    pub fn open_key(&self) -> Option<i64> {
        self.open_key_ns().map(|key| key.0)
    }

    pub(crate) fn open_key_ns(&self) -> Option<InstantNs> {
        match &self.state {
            FormingState::Open { key, .. } => Some(*key),
            _ => None,
        }
    }

    /// Latest retained fine timestamp.
    pub fn last_ts(&self) -> Option<i64> {
        self.bars().and_then(|bars| last_timestamp(bars).ok())
    }

    /// Fine rows of the open period.
    pub fn bars(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::Open { bars, .. } => Some(bars),
            _ => None,
        }
    }

    #[doc(hidden)]
    pub fn empty_raw_seed(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::EmptySeed(seed) => Some(seed),
            _ => None,
        }
    }

    #[doc(hidden)]
    pub fn raw_bars_or_seed(&self) -> Option<&DataFrame> {
        self.bars().or_else(|| self.empty_raw_seed())
    }

    /// Set the result types of an empty display from its raw input schema.
    #[doc(hidden)]
    pub fn type_empty_display(
        &self,
        frame: &mut DataFrame,
        budget: &mut impl BudgetArg,
    ) -> Result<()> {
        let budget = budget.ar7_budget();
        if let Some(seed) = self.empty_raw_seed() {
            *frame = self.spec.retype_empty_frame(seed, frame, &budget)?;
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn same_cumulators(&self, spec: &AggSpec, names: &[String]) -> bool {
        self.spec.equivalent_for(spec, names)
    }

    pub(crate) fn current_row(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::Open { aggregate, .. } => {
                aggregate.as_ref().map(RunningAggregate::current)
            }
            _ => None,
        }
    }
}

fn last_timestamp(bars: &DataFrame) -> Result<i64> {
    let (ts, _) = require_datetime(bars.index(), true, "an open period needs a DatetimeIndex")?;
    ts.last()
        .copied()
        .ok_or_else(|| VolasError::Value("an open period needs at least one bar".into()))
}

fn defer_non_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error @ VolasError::Memory(_)) => Err(error),
        Err(_) => Ok(None),
    }
}

fn check_raw_against_display(
    raw: &DataFrame,
    display: &DataFrame,
    display_tz: &Tz,
    spec: &AggSpec,
) -> std::result::Result<(), TimeError> {
    let (_, raw_tz) = require_datetime(
        raw.index(),
        true,
        "forming bar fine rows require a DatetimeIndex",
    )?;
    if raw.names() != display.names() || raw_tz != display_tz {
        return Err(TimeError::InvalidFormingBar(
            "fine schema or timezone differs from the display".into(),
        ));
    }
    for ((name, fine), coarse) in raw
        .names()
        .iter()
        .zip(raw.columns())
        .zip(display.columns())
    {
        check_display_dtype(spec.op_for(name), name, fine.dtype(), coarse.dtype())?;
    }
    Ok(())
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
