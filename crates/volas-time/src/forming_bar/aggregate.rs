use volas_core::{
    AdmittedPlan, BufferKind, CombineOp, DataFrame, IndexKind, MaterializationPlan, MemoryBudget,
    PlanSlot, Result, RowGroups, Tz, VolasError,
};

use crate::agg::AggSpec;
use crate::fold_input::{AdmittedAppend, AdmittedBar, CheckpointFold, FoldLayout};
use crate::fold_plan::{
    frame_output_floor, row_positions, words, FrameFold, FrameFoldError, GridLabels, ROLE,
};
use crate::time_frame::{period_key, TimeFrame};

use super::{check_tz_awareness, last_timestamp};

/// The running aggregate and checkpoint for an open period.
#[derive(Clone)]
pub(crate) struct RunningAggregate {
    current: DataFrame,
    ops: Vec<(usize, usize, CombineOp)>,
    checkpoint: CheckpointFold,
    tf: TimeFrame,
    last_ts: i64,
}

/// All buffers for the current aggregate.
pub(crate) struct RunningAggregatePlan<'g, 's> {
    bars: &'s DataFrame,
    positions: &'g [usize],
    current: FrameFold<'g, 's>,
    index: GridLabels<'g>,
    ops: PlanSlot,
}

impl<'g, 's> RunningAggregatePlan<'g, 's> {
    pub(crate) fn output_floor(bars: &DataFrame, spec: &AggSpec) -> u128 {
        let frame = frame_output_floor(bars, 1, |name, dtype| {
            spec.op_for(name).result_dtype(dtype)
        });
        frame
            + std::mem::size_of::<i64>() as u128
            + bars.width() as u128 * std::mem::size_of::<(usize, usize, CombineOp)>() as u128
    }

    pub(crate) fn new(
        mat: &mut MaterializationPlan,
        bars: &'s DataFrame,
        positions: &'g [usize],
        key: &'g [i64; 1],
        spec: &AggSpec,
    ) -> Result<Self> {
        let groups = RowGroups::single(positions, bars.height()).map_err(|(_, e)| e)?;
        let current = FrameFold::new(mat, bars, groups, spec, None)?;
        Ok(Self {
            bars,
            positions,
            current,
            index: GridLabels::new(mat, key, 1),
            ops: words::<(usize, usize, CombineOp)>(mat, bars.width()),
        })
    }

    pub(crate) fn execute(
        self,
        admitted: &mut AdmittedPlan,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        last_ts: i64,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<RunningAggregate, FrameFoldError> {
        let width = self.bars.width();
        let index = self.index.execute(self.bars.index().name(), tz, admitted)?;
        let current = self.current.execute(index, admitted)?;
        let mut ops = admitted.alloc_vec(self.ops, width)?;
        ops.extend(
            self.bars
                .names()
                .iter()
                .enumerate()
                .map(|(i, name)| (i, i, spec.op_for(name))),
        );
        let layout = FoldLayout::new(
            self.bars,
            |name| spec.op_for(name),
            spec.reduction_options(),
        )?;
        let checkpoint = layout.seed_checkpoint(self.bars, self.positions, budget)?;
        Ok(RunningAggregate {
            current,
            ops,
            checkpoint,
            tf,
            last_ts,
        })
    }
}

/// Internal timed, schema-admitted bar on a grid.
pub(crate) struct TimedBar<'b, 'a, 'p, 'z> {
    bar: &'b AdmittedBar<'a, 'p>,
    tf: TimeFrame,
    tz: &'z Tz,
    timestamp: i64,
    key: i64,
}

impl<'b, 'a, 'p, 'z> TimedBar<'b, 'a, 'p, 'z> {
    pub(crate) fn new(bar: &'b AdmittedBar<'a, 'p>, tf: TimeFrame, tz: &'z Tz) -> Result<Self> {
        let IndexKind::Datetime(ts, zone) = bar.rows().index().kind() else {
            return Err(VolasError::Value("a timed bar requires a DatetimeIndex".into()));
        };
        check_tz_awareness(zone, tz)?;
        let timestamp = ts[0];
        let key = tf.period_start(timestamp, tz)?;
        Ok(Self {
            bar,
            tf,
            tz,
            timestamp,
            key,
        })
    }

    pub(crate) fn key(&self) -> i64 {
        self.key
    }

    pub(crate) fn bar(&self) -> &'b AdmittedBar<'a, 'p> {
        self.bar
    }

    pub(crate) fn timestamp(&self) -> i64 {
        self.timestamp
    }

    pub(crate) fn time_frame(&self) -> TimeFrame {
        self.tf
    }

    pub(crate) fn zone(&self) -> &'z Tz {
        self.tz
    }
}

impl RunningAggregate {
    pub(crate) fn new_in_budget(
        bars: &DataFrame,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let key = [period_key(bars, tf, tz)?];
        let last_ts = last_timestamp(bars)?;
        let mut scope = budget.scope();
        let positions = row_positions(bars.height(), &mut scope)?;
        scope.mark_transient();
        let mut mat = MaterializationPlan::new(ROLE, 1);
        let plan = RunningAggregatePlan::new(&mut mat, bars, &positions, &key, spec)?;
        let mut admitted = mat.admit(&mut scope)?;
        let aggregate = plan.execute(&mut admitted, spec, tf, tz, last_ts, &mut scope)?;
        admitted.finish();
        drop(positions);
        scope.commit();
        Ok(aggregate)
    }

    pub(crate) fn from_current(
        current: DataFrame,
        timed: &TimedBar<'_, '_, '_, '_>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let bar = timed.bar();
        let width = bar.rows().width();
        let mut scope = budget.scope();
        let checkpoint = bar.seed_checkpoint(&mut scope)?;
        let (plan, slot) = MaterializationPlan::single(
            "period fold operations",
            width,
            BufferKind::RawWords {
                count: width,
                elem_bytes: std::mem::size_of::<(usize, usize, CombineOp)>(),
            },
        );
        let mut admitted = plan.admit(&mut scope)?;
        let mut ops = admitted.alloc_vec(slot, width)?;
        admitted.finish();
        ops.extend((0..width).map(|i| {
            (
                i,
                i,
                bar.operation(i)
                    .expect("an admitted bar covers its complete schema"),
            )
        }));
        scope.commit();
        Ok(Self {
            current,
            ops,
            checkpoint,
            tf: timed.time_frame(),
            last_ts: timed.timestamp(),
        })
    }

    pub(crate) fn current(&self) -> &DataFrame {
        &self.current
    }

    pub(crate) fn retained_bytes(&self) -> u128 {
        let mut total = self.current.storage_bytes();
        total = total.saturating_add(
            (self.ops.capacity() as u128)
                .saturating_mul(std::mem::size_of::<(usize, usize, CombineOp)>() as u128),
        );
        total.saturating_add(self.checkpoint.retained_bytes())
    }

    #[cfg(test)]
    pub(crate) fn has_previous(&self) -> bool {
        self.checkpoint.has_previous()
    }

    #[cfg(test)]
    pub(crate) fn publish_bar(
        &mut self,
        append: AdmittedAppend<'_, '_>,
        timed: &TimedBar<'_, '_, '_, '_>,
        previous: i64,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.publish_bar_checked(append, timed, previous, budget, &mut |_, _| Ok(()))?;
        Ok(())
    }

    pub(crate) fn publish_bar_checked(
        &mut self,
        append: AdmittedAppend<'_, '_>,
        timed: &TimedBar<'_, '_, '_, '_>,
        previous: i64,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<DataFrame> {
        if timed.tf != self.tf
            || timed.tz != self.grid().1
            || timed.key != self.grid().0
            || previous != self.last_ts
        {
            return Err(VolasError::Value(
                "period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp"
                    .into(),
            ));
        }
        let timestamp = timed.timestamp;
        let replaces = append.replaces();
        let row_buf = volas_core::reserve_rows(self.current.width(), "frame columns")?;
        let plan = timed.bar.prepare_checkpoint(
            &mut self.current,
            &self.ops,
            &mut self.checkpoint,
            replaces,
        )?;
        let raw = plan.land_checked(budget, |budget| append.reserve(budget), check_i64)?;
        raw.land();
        self.last_ts = timestamp;
        Ok(self.current.clone_into_vec(row_buf))
    }

    fn grid(&self) -> (i64, &Tz) {
        match self.current.index().kind() {
            IndexKind::Datetime(ts, tz) => (ts[0], tz),
            _ => unreachable!("a period aggregate has a datetime grid"), // LCOV_EXCL_LINE
        }
    }
}

pub(crate) fn materialize_new_period(
    proof: &AdmittedBar<'_, '_>,
    timed: &TimedBar<'_, '_, '_, '_>,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<(DataFrame, DataFrame, RunningAggregate)> {
    let bars = proof.rows();
    let tz = timed.zone();
    let key = [timed.key()];
    let mut mat = MaterializationPlan::new(ROLE, 2);
    let open_plan = bars.plan_owned_slice(0, 1, &mut mat);
    let labels = GridLabels::new(&mut mat, &key, 1);
    let row_plan = proof.plan_reduction(&mut mat)?;
    let mut scope = budget.scope();
    let mut admitted = mat.admit(&mut scope)?;
    let name = index_name.map(str::to_owned);
    let next_open = open_plan.execute(&mut admitted, name.clone(), tz.clone())?;
    let current = row_plan
        .execute(
            labels.execute(name.as_deref(), tz, &mut admitted)?,
            &mut admitted,
        )?
        .into_frame();
    let new_row = current.try_clone()?;
    let next_agg = RunningAggregate::from_current(current, timed, &mut scope)?;
    admitted.finish();
    scope.commit();
    Ok((next_open, new_row, next_agg))
}
