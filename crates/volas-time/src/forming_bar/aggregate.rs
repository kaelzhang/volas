use volas_core::{BudgetScope, DataFrame, MemoryBudget, Result, RowGroups, Tz};

use crate::agg::AggSpec;
use crate::fold_input::CheckpointFold;
use crate::fold_plan::{row_positions, CheckI64, FrameFold, FrameFoldError, GridLabels};
use crate::time_frame::{period_key, TimeFrame};

/// The running aggregate and checkpoint for an open period.
pub(crate) struct RunningAggregate {
    current: DataFrame,
    checkpoint: CheckpointFold,
}

/// All buffers for the current aggregate.
pub(crate) struct RunningAggregatePlan<'g, 's> {
    bars: &'s DataFrame,
    positions: &'g [usize],
    current: FrameFold<'g, 's>,
    index: GridLabels<'g>,
}

impl<'g, 's> RunningAggregatePlan<'g, 's> {
    pub(crate) fn new(
        bars: &'s DataFrame,
        positions: &'g [usize],
        key: &'g [i64; 1],
        spec: &AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let groups = RowGroups::single(positions, bars.height()).map_err(|(_, e)| e)?;
        let current = FrameFold::new(bars, groups, spec, None, budget)?;
        Ok(Self {
            bars,
            positions,
            current,
            index: GridLabels::new(key, 1),
        })
    }

    pub(crate) fn output_bytes(&self, spec: &AggSpec) -> u128 {
        self.current
            .output_bytes()
            .saturating_add(CheckpointFold::seed_bytes(self.bars, self.positions, spec))
    }

    pub(crate) fn execute(
        self,
        spec: &AggSpec,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<RunningAggregate, FrameFoldError> {
        let mut scope = budget.scope();
        let current_bytes = self.current.output_bytes();
        let seed_bytes = CheckpointFold::seed_bytes(self.bars, self.positions, spec);
        let mut prefund = scope
            .workspace(crate::fold_plan::ROLE)
            .admit_batch(self.bars.width(), current_bytes.saturating_add(seed_bytes))?;
        let index = self.index.execute(self.bars.index().name(), tz, &mut scope)?;
        prefund.release(current_bytes);
        let current = self.current.execute(index, &mut scope, check_i64)?;
        prefund.release(seed_bytes);
        let checkpoint = CheckpointFold::seed(self.bars, self.positions, spec, &mut scope)?;
        drop(prefund);
        scope.commit();
        Ok(RunningAggregate { current, checkpoint })
    }
}

impl RunningAggregate {
    pub(crate) fn new_in_budget(
        bars: &DataFrame,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::build(bars, spec, tf, tz, check_i64, budget).map_err(Into::into)
    }

    fn build(
        bars: &DataFrame,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, FrameFoldError> {
        let key = [period_key(bars, tf, tz)?.0];
        let mut scope = budget.scope();
        let positions = row_positions(bars.height(), &mut scope)?;
        let plan = RunningAggregatePlan::new(bars, positions.as_slice(), &key, spec, &mut scope)?;
        let aggregate = plan.execute(spec, tz, check_i64, &mut scope)?;
        drop(positions);
        aggregate.current.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(aggregate)
    }

    pub(super) fn from_record(
        bars: &DataFrame,
        display: &DataFrame,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        use volas_core::{NanPolicy, VolasError};
        match Self::build(bars, spec, tf, tz, None, budget) {
            Ok(aggregate) => Ok(aggregate),
            Err(FrameFoldError::Reduction(VolasError::Overflow(_) | VolasError::PrecisionLoss(_))) => {
                Self::from_deferred_row(bars, display, spec, budget)
            }
            Err(FrameFoldError::Reduction(VolasError::Value(_)))
                if spec.reduction_options().nan_policy == NanPolicy::Raise =>
            {
                Self::from_deferred_row(bars, display, spec, budget)
            }
            Err(error) => Err(error.into()),
        }
    }

    fn from_deferred_row(
        bars: &DataFrame,
        display: &DataFrame,
        spec: &AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        let end = display.height();
        let current = display.slice_rows_in_budget(end - 1, end, volas_core::SliceMode::LiveAppend, &mut scope)?;
        let positions = row_positions(bars.height(), &mut scope)?;
        let checkpoint = CheckpointFold::seed(bars, positions.as_slice(), spec, &mut scope)?;
        current.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(Self { current, checkpoint })
    }

    pub(crate) fn current(&self) -> &DataFrame {
        &self.current
    }

    pub(super) fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.current.admit_storage_in(scope)?;
        self.checkpoint.admit_in(scope)
    }

    pub(super) fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        Ok(Self {
            current: self.current.try_clone_in_budget(budget)?,
            checkpoint: self.checkpoint.clone(),
        })
    }

    pub(super) fn advance(
        &self,
        fine: &DataFrame,
        spec: &AggSpec,
        replace: bool,
        check: &mut CheckI64<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let (checkpoint, current) = self.checkpoint.advance(&self.current, fine, spec, replace, check, budget)?;
        Ok(Self { current, checkpoint })
    }
}
