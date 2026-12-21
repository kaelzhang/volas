use volas_core::budget::{LeaseBag, MemoryBudget, MemoryReservation, OwnerDescriptor};
use volas_core::{Column, DataFrame, Result, RowGroups, SliceMode, Tz};

use crate::agg::AggSpec;
use crate::fold_input::{checkpoint_seed_bytes, CheckpointFold};
use crate::fold_plan::{
    checked_add_bytes, row_positions, slice_rows_admitted_funded, CheckI64, FrameFold,
    FrameFoldError, GridLabels, ROLE,
};
use crate::time_frame::{period_key, TimeFrame};

/// The running aggregate and checkpoint for an open period.
pub(crate) struct RunningAggregate {
    current: DataFrame,
    checkpoint: CheckpointFold,
    // Declared AFTER `current` and `checkpoint` so storage drops before leases release.
    _leases: LeaseBag,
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
        budget: &MemoryBudget,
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

    pub(crate) fn total_bytes(&self, spec: &AggSpec) -> Result<u128> {
        let idx_bytes = self.index.bytes()?;
        let fold_bytes = self.current.output_bytes()?;
        let seed_bytes = checkpoint_seed_bytes(self.bars, self.positions, spec)?;
        checked_add_bytes(checked_add_bytes(idx_bytes, fold_bytes, ROLE)?, seed_bytes, ROLE)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_funded_with_share(
        self,
        spec: &AggSpec,
        index_name: Option<&str>,
        tz: &Tz,
        preflight: Option<&mut MemoryReservation>,
        check_i64: Option<&mut CheckI64<'_>>,
        share_from: Option<&[Column]>,
        budget: &MemoryBudget,
    ) -> std::result::Result<RunningAggregate, FrameFoldError> {
        if check_i64.is_none() {
            self.current.check()?;
        }
        let mut owned_preflight = if preflight.is_none() {
            Some(budget.try_reserve(self.total_bytes(spec)?, ROLE)?)
        } else {
            None
        };
        let mut pf = preflight.or(owned_preflight.as_mut());

        let idx_bytes = self.index.bytes()?;
        if let Some(p) = pf.as_mut() {
            p.shrink(idx_bytes.min(u64::MAX as u128) as u64);
        }
        let index = self.index.execute(index_name, tz, budget)?;

        let parts = self
            .current
            .execute_parts_funded(budget, pf.as_deref_mut(), check_i64, share_from)??;

        let seed_bytes = checkpoint_seed_bytes(self.bars, self.positions, spec)?;
        if let Some(p) = pf {
            p.shrink(seed_bytes.min(u64::MAX as u128) as u64);
        }
        let checkpoint = CheckpointFold::seed(self.bars, self.positions, spec, budget)?;
        drop(owned_preflight);

        let current = parts.into_frame(index, budget)?;
        let leases = checkpoint.admit_on(budget)?;
        Ok(RunningAggregate {
            current,
            checkpoint,
            _leases: leases,
        })
    }

    pub(crate) fn execute(
        self,
        spec: &AggSpec,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        budget: &MemoryBudget,
    ) -> std::result::Result<RunningAggregate, FrameFoldError> {
        let index_name = self.bars.index().name();
        self.execute_funded_with_share(spec, index_name, tz, None, check_i64, None, budget)
    }
}

impl RunningAggregate {
    pub(crate) fn new_funded(
        bars: &DataFrame,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        Self::build(bars, spec, tf, tz, check_i64, budget).map_err(Into::into)
    }

    fn build(
        bars: &DataFrame,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        check_i64: Option<&mut CheckI64<'_>>,
        budget: &MemoryBudget,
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
        budget: &MemoryBudget,
    ) -> Result<Self> {
        use volas_core::{NanPolicy, VolasError};
        match Self::build(bars, spec, tf, tz, None, budget) {
            Ok(aggregate) => Ok(aggregate),
            Err(FrameFoldError::Reduction(
                VolasError::Overflow(_) | VolasError::PrecisionLoss(_),
            )) => Self::from_deferred_row(bars, display, spec, budget),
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
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let end = display.height();
        let mut current = slice_rows_admitted_funded(
            display,
            end - 1,
            end,
            SliceMode::LiveAppend,
            budget,
            "running aggregate",
        )?;
        let positions = row_positions(bars.height(), budget)?;
        let checkpoint = CheckpointFold::seed(bars, positions.as_slice(), spec, budget)?;
        drop(positions);
        current.admit_on(budget, "running aggregate")?;
        let leases = checkpoint.admit_on(budget)?;
        Ok(Self {
            current,
            checkpoint,
            _leases: leases,
        })
    }

    pub(crate) fn current(&self) -> &DataFrame {
        &self.current
    }

    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.current.collect_owners(out)?;
        self.checkpoint.collect_owners(out)
    }

    pub(super) fn try_clone_funded(&self, budget: &MemoryBudget) -> Result<Self> {
        let current = self.current.try_clone_funded(budget)?;
        let leases = self.checkpoint.admit_on(budget)?;
        Ok(Self {
            current,
            checkpoint: self.checkpoint.clone(),
            _leases: leases,
        })
    }

    pub(super) fn advance(
        &self,
        fine: &DataFrame,
        spec: &AggSpec,
        replace: bool,
        check: &mut CheckI64<'_>,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let (checkpoint, current, leases) =
            self.checkpoint
                .advance(&self.current, fine, spec, replace, check, budget)?;
        Ok(Self {
            current,
            checkpoint,
            _leases: leases,
        })
    }
}
