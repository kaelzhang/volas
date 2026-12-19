use volas_core::materialization::{AdmittedVec, AllocSink};
use volas_core::{
    BudgetScope, Column, DataFrame, Index, MemoryBudget, Result, RowGroups, ServingLeases, Tz,
};

use crate::agg::AggSpec;
use crate::fold_input::CheckpointFold;
use crate::fold_plan::{row_positions, CheckI64, FrameFold, FrameFoldError, GridLabels};
use crate::time_frame::{period_key, TimeFrame};

/// The running aggregate and checkpoint for an open period.
pub(crate) struct RunningAggregate {
    current: DataFrame,
    checkpoint: CheckpointFold,
    _leases: ServingLeases,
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
        self.index
            .bytes()
            .saturating_add(self.current.execute_bytes())
            .saturating_add(CheckpointFold::seed_bytes(self.bars, self.positions, spec))
    }

    pub(crate) fn admit_shared(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.current.admit_shared(scope)
    }

    pub(crate) fn execute_parts_in(
        self,
        spec: &AggSpec,
        index_name: Option<&str>,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        share_from: Option<&[Column]>,
        sink: &mut AllocSink<'_, '_>,
    ) -> std::result::Result<(AdmittedVec<String>, AdmittedVec<Column>, Index, CheckpointFold), FrameFoldError> {
        if check_i64.is_none() {
            self.current.check()?;
        }
        let index = self.index.execute_in(index_name, tz, sink)?;
        let (names, columns) = self.current.execute_parts_in(sink, check_i64, share_from)?;
        let checkpoint = CheckpointFold::seed_in(self.bars, self.positions, spec, sink)?;
        Ok((names, columns, index, checkpoint))
    }

    pub(crate) fn execute(
        self,
        spec: &AggSpec,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<RunningAggregate, FrameFoldError> {
        if check_i64.is_none() {
            self.current.check()?;
        }
        let _shared_leases = {
            let mut lease_scope = budget.scope();
            self.current.admit_shared(&mut lease_scope)?;
            lease_scope.commit_leased()
        };
        let mut scope = budget.scope();
        let total_bytes = self.output_bytes(spec);
        let width = self.bars.width();
        let index_name = self.bars.index().name();
        let (names, columns, index, checkpoint) = {
            let mut sink = scope.pre_reserve(crate::fold_plan::ROLE, width, total_bytes)?;
            self.execute_parts_in(spec, index_name, tz, check_i64, None, &mut sink)?
        };
        let aggregate = RunningAggregate::from_parts(names, columns, index, checkpoint, &mut scope)?;
        scope.commit();
        Ok(aggregate)
    }
}

impl RunningAggregate {
    pub(crate) fn from_parts(
        names: AdmittedVec<String>,
        columns: AdmittedVec<Column>,
        index: Index,
        checkpoint: CheckpointFold,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        let current = DataFrame::from_admitted_parts(names, columns, index, scope)?;
        Ok(Self { current, checkpoint, _leases: ServingLeases::default() })
    }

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
        let positions = row_positions(bars.height(), budget)?;
        let plan = RunningAggregatePlan::new(bars, positions.as_slice(), &key, spec, budget)?;
        let aggregate = plan.execute(spec, tz, check_i64, budget)?;
        drop(positions);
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
        let end = display.height();
        let current = display.slice_rows_in_budget(end - 1, end, volas_core::SliceMode::LiveAppend, budget)?;
        let positions = row_positions(bars.height(), budget)?;
        let checkpoint = CheckpointFold::seed(bars, positions.as_slice(), spec, budget)?;
        drop(positions);
        let mut scope = budget.scope();
        current.admit_storage_in(&mut scope)?;
        let leases = scope.commit_leased();
        Ok(Self { current, checkpoint, _leases: leases })
    }

    pub(crate) fn current(&self) -> &DataFrame {
        &self.current
    }

    pub(super) fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.current.admit_storage_in(scope)?;
        self.checkpoint.admit_in(scope)
    }

    pub(super) fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let current = self.current.try_clone_in_budget(budget)?;
        let mut scope = budget.scope();
        self.checkpoint.admit_in(&mut scope)?;
        let checkpoint = self.checkpoint.clone();
        let leases = scope.commit_leased();
        Ok(Self { current, checkpoint, _leases: leases })
    }

    pub(super) fn advance(
        &self,
        fine: &DataFrame,
        spec: &AggSpec,
        replace: bool,
        check: &mut CheckI64<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let (checkpoint, current, leases) =
            self.checkpoint.advance(&self.current, fine, spec, replace, check, budget)?;
        Ok(Self { current, checkpoint, _leases: leases })
    }
}
