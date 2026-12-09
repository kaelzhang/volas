//! The running aggregate and its before-last checkpoint. Only the latest fine
//! bar can be revised, so even min/max need just this checkpoint, not a tree.

use std::borrow::Cow;
use volas_core::{
    AdmittedPlan, CheckpointFold, CombineOp, DataFrame, FoldLayout, IndexKind,
    MaterializationPlan, MemoryBudget, PlanSlot, Result, RowGroups, Tz, VolasError,
};

use crate::{AggSpec, OpenPeriod, TimeFrame};
use crate::cumulate::{aggregate_period_named, period_key};
use crate::fold_plan::{frame_output_floor, row_positions, words, FrameFold, FrameFoldError, GridLabels, ROLE};

/// The aggregate of an open period, plus the aggregate excluding its latest bar.
/// Kept separately from the raw [`OpenPeriod`] value: writes or schema changes
/// rebuild this state from that value; ordinary appends and re-sends reuse it.
#[derive(Clone)]
pub struct PeriodAggregate {
    current: DataFrame,
    before_last: DataFrame,
    ops: Vec<(usize, usize, CombineOp)>,
    checkpoint: CheckpointFold,
    tf: TimeFrame,
    last_ts: i64,
}

/// All buffers for the current aggregate and the before-last checkpoint.
pub(crate) struct PeriodPlan<'g, 's> {
    bars: &'s DataFrame,
    positions: &'g [usize],
    current: FrameFold<'g, 's>,
    before: Option<FrameFold<'g, 's>>,
    index: GridLabels<'g>,
    ops: PlanSlot,
}

impl<'g, 's> PeriodPlan<'g, 's> {
    pub(crate) fn output_floor(bars: &DataFrame, rows: usize, spec: &AggSpec) -> u128 {
        let frames = 1 + u128::from(rows > 1);
        let frame = frame_output_floor(bars, 1, |name, dtype| {
            spec.agg_for(name).as_combine_op().result_dtype(dtype)
        });
        frame * frames + std::mem::size_of::<i64>() as u128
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
        let before = if positions.len() > 1 {
            let groups = RowGroups::single(&positions[..positions.len() - 1], bars.height()).map_err(|(_, e)| e)?;
            Some(FrameFold::new(mat, bars, groups, spec, None)?)
        } else {
            None
        };
        Ok(Self {
            bars, positions, current, before,
            index: GridLabels::new(mat, key, 1),
            ops: words::<(usize, usize, CombineOp)>(mat, bars.width()),
        })
    }

    pub(crate) fn execute(
        self, admitted: &mut AdmittedPlan, spec: &AggSpec, tf: TimeFrame, tz: &Tz,
        last_ts: i64, budget: &mut MemoryBudget,
    ) -> std::result::Result<PeriodAggregate, FrameFoldError> {
        let width = self.bars.width();
        let index = self.index.execute(self.bars.index().name(), tz, admitted)?;
        let current = self.current.execute(index, admitted)?;
        let before_last = match self.before {
            Some(plan) => plan.execute((**current.index()).clone(), admitted)?,
            None => current.try_clone()?,
        };
        let mut ops = admitted.alloc_vec(self.ops, width)?;
        ops.extend(self.bars.names().iter().enumerate().map(|(i, name)| (i, i, spec.agg_for(name).as_combine_op())));
        let layout = FoldLayout::new(self.bars, |name| spec.agg_for(name).as_combine_op(), spec.reduction_options())?;
        let checkpoint = layout.seed_checkpoint(self.bars, self.positions, budget)?;
        Ok(PeriodAggregate { current, before_last, ops, checkpoint, tf, last_ts })
    }
}

impl PeriodAggregate {
    /// Build the checkpoints once from the period's distinct, ordered fine bars.
    pub fn new(open: &OpenPeriod, spec: &AggSpec, tf: TimeFrame, tz: &Tz) -> Result<Self> {
        let bars = open.bars();
        let key = [period_key(bars, tf, tz)?];
        let mut budget = MemoryBudget::host_default();
        let positions = row_positions(bars.height(), &mut budget)?;
        let mut mat = MaterializationPlan::new(ROLE, 1 + usize::from(bars.height() > 1));
        let plan = PeriodPlan::new(&mut mat, bars, &positions, &key, spec)?;
        let mut admitted = mat.admit(&mut budget)?;
        let aggregate = plan.execute(&mut admitted, spec, tf, tz, open.last_ts(), &mut budget)?;
        admitted.finish();
        Ok(aggregate)
    }

    /// Publish the first period row with its complete reduction state.
    pub fn start(target: &mut DataFrame, timed: &crate::TimedBar<'_, '_, '_, '_>) -> Result<Self> {
        let name = target.index().name().map(str::to_owned);
        timed.start_named(target, name, &mut MemoryBudget::host_default())
    }

    pub(crate) fn from_current(
        current: DataFrame,
        timed: &crate::TimedBar<'_, '_, '_, '_>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let bar = timed.bar();
        let checkpoint = bar.seed_checkpoint(budget)?;
        let before_last = current.try_clone()?;
        let mut ops = volas_core::reserve_rows(bar.rows().width(), "period fold operations")?;
        ops.extend((0..bar.rows().width()).map(|i| {
            (i, i, bar.operation(i).expect("an admitted bar covers its complete schema"))
        }));
        Ok(Self { current, before_last, ops, checkpoint, tf: timed.time_frame(), last_ts: timed.timestamp() })
    }

    /// The aggregate row, labelled on the frame's grid.
    pub fn current(&self) -> &DataFrame {
        &self.current
    }

    /// The visible aggregate at the branch a proposed push would continue.
    /// A first-bar correction has no prefix.
    pub fn prefix(&self, resent: bool) -> Option<&DataFrame> {
        if !resent { Some(&self.current) }
        else if self.checkpoint.has_previous() { Some(&self.before_last) }
        else { None }
    }

    /// Admit one bar for this period and bind its eventual push to this exact
    /// aggregate. A re-send must name the latest bar; a fresh bar must follow it.
    pub fn check_push<'a, 'r>(&'a mut self, bar: &'r DataFrame, resent: bool) -> Result<PeriodPush<'a, 'r>> {
        let bars = self.admit_bar(bar)?;
        let timestamp = timestamp_at(&bars);
        let (key, tz) = self.grid();
        if self.tf.period_start(timestamp, tz)? != key
            || (resent && timestamp != self.last_ts) || (!resent && timestamp <= self.last_ts) {
            return Err(VolasError::Value("period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp".into()));
        }
        Ok(PeriodPush { aggregate: self, bars, resent, timestamp })
    }

    /// Reduce the first bar of a later period once, then bind publication to this
    /// aggregate. The caller may append `current()` before landing the restart.
    pub fn check_restart<'a>(&'a mut self, bar: &DataFrame, spec: &AggSpec) -> Result<PeriodRestart<'a>> {
        let bars = self.admit_bar(bar)?;
        if self.checkpoint.reduction_options() != spec.reduction_options()
            || self.current.names().iter().zip(&self.ops).any(|(name, &(_, _, op))| spec.agg_for(name).as_combine_op() != op)
        {
            return Err(VolasError::Value("period aggregate restart must keep its aggregation spec".into()));
        }
        let (_, tz) = self.grid();
        let mut budget = MemoryBudget::host_default();
        let current = aggregate_period_named(&bars, spec, self.tf, tz, self.current.index().name(), &mut budget)?;
        if timestamp_at(&current) <= timestamp_at(&self.current) {
            return Err(VolasError::Value("period aggregate restart requires a later period".into()));
        }
        let layout = FoldLayout::new(&bars, |name| spec.agg_for(name).as_combine_op(), spec.reduction_options())?;
        let checkpoint = layout.seed_checkpoint(&bars, &[0], &mut budget)?;
        let before_last = current.try_clone()?;
        Ok(PeriodRestart {
            aggregate: self, current, before_last, checkpoint, last_ts: timestamp_at(&bars),
        })
    }

    /// Start a later period on the same grid with the same raw schema and options.
    pub fn restart_bar(&mut self, target: &mut DataFrame, timed: &crate::TimedBar<'_, '_, '_, '_>) -> Result<()> {
        if timed.time_frame() != self.tf || timed.zone() != self.grid().1 || timed.key() <= self.grid().0 {
            return Err(VolasError::Value("period aggregate restart requires a later period on the same grid".into()));
        }
        self.checkpoint.check_bar(timed.bar())?;
        let next = timed.start_named(target, self.current.index().name().map(str::to_owned), &mut MemoryBudget::host_default())?;
        *self = next;
        Ok(())
    }

    /// Advance the open period and both checkpoints as one checked publication.
    pub fn push_bar(&mut self, timed: crate::OpenBar<'_, '_, '_, '_, '_>) -> Result<()> {
        self.publish_bar(timed, None, &mut MemoryBudget::host_default())
    }

    pub(crate) fn publish_bar(
        &mut self,
        timed: crate::OpenBar<'_, '_, '_, '_, '_>,
        target: Option<&mut DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        if timed.time_frame() != self.tf || timed.zone() != self.grid().1
            || timed.key() != self.grid().0 || timed.previous() != self.last_ts
        {
            return Err(VolasError::Value("period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp".into()));
        }
        if let Some(frame) = target.as_deref() {
            if !matches!(frame.index().kind(), IndexKind::Datetime(keys, tz)
                if keys.last() == Some(&timed.key()) && tz == timed.zone())
            {
                return Err(VolasError::Value("forming row is outside the checkpoint's time grid".into()));
            }
        }
        let timestamp = timed.timestamp();
        let plan = timed.bar().prepare_checkpoint(
            &mut self.current, &mut self.before_last, &self.ops, &mut self.checkpoint, timed.replaces(),
        )?;
        let append = timed.into_append();
        let reserve_raw = |budget: &mut MemoryBudget| append.reserve(budget);
        let raw = match target {
            Some(target) => plan.fold(target, budget, reserve_raw)?,
            None => plan.land(budget, reserve_raw)?,
        };
        raw.land();
        self.last_ts = timestamp;
        Ok(())
    }

    /// Publish the full candidate to the forming row and the raw period.
    /// The bound fold checks each displayed column's numeric result and retained
    /// history in destination order before either the display or raw period changes.
    pub fn fold_bar(
        &mut self,
        target: &mut DataFrame,
        timed: crate::OpenBar<'_, '_, '_, '_, '_>,
    ) -> Result<()> {
        self.publish_bar(timed, Some(target), &mut MemoryBudget::host_default())
    }

    fn grid(&self) -> (i64, &Tz) {
        match self.current.index().kind() {
            IndexKind::Datetime(ts, tz) => (ts[0], tz),
            _ => unreachable!("a period aggregate has a datetime grid"), // LCOV_EXCL_LINE
        }
    }

    fn admit_bar<'r>(&self, bar: &'r DataFrame) -> Result<Cow<'r, DataFrame>> {
        if bar.height() != 1 {
            return Err(VolasError::Shape("a period aggregate takes exactly one fine bar".into()));
        }
        let IndexKind::Datetime(_, tz) = bar.index().kind() else {
            return Err(VolasError::Value("a period aggregate requires a DatetimeIndex".into()));
        };
        if tz.is_aware() != self.grid().1.is_aware() {
            return Err(VolasError::Value("fine bar timezone awareness differs from its grid".into()));
        }
        self.checkpoint.admit_raw(bar)
    }

    /// Continue the typed checkpoint from an admitted raw bar.
    pub(crate) fn push_admitted(&mut self, bar: &DataFrame, resent: bool, timestamp: i64) -> Result<()> {
        self.current.fold_with_checkpoint(&mut self.before_last, bar, &self.ops, &mut self.checkpoint, resent)?;
        self.last_ts = timestamp;
        Ok(())
    }
}

/// A schema- and time-checked push, tied to its aggregate until publication.
pub struct PeriodPush<'a, 'r> {
    aggregate: &'a mut PeriodAggregate,
    bars: Cow<'r, DataFrame>,
    resent: bool,
    timestamp: i64,
}
impl PeriodPush<'_, '_> {
    /// Publish the admitted bar. Arithmetic failures leave the aggregate unchanged.
    pub fn land(self) -> Result<()> { self.aggregate.push_admitted(&self.bars, self.resent, self.timestamp) }
}

/// A checked restart whose reduced row is produced only by the aggregation owner.
pub struct PeriodRestart<'a> {
    aggregate: &'a mut PeriodAggregate,
    current: DataFrame,
    before_last: DataFrame,
    checkpoint: CheckpointFold,
    last_ts: i64,
}
impl PeriodRestart<'_> {
    /// The admitted coarse row before either frame or aggregate is changed.
    pub fn current(&self) -> &DataFrame { &self.current }
    /// Publish the restart after its checked row has been accepted by the caller.
    pub fn land(self) {
        self.aggregate.current = self.current;
        self.aggregate.before_last = self.before_last;
        self.aggregate.checkpoint = self.checkpoint;
        self.aggregate.last_ts = self.last_ts;
    }
}

fn timestamp_at(frame: &DataFrame) -> i64 {
    match frame.index().kind() {
        IndexKind::Datetime(ts, _) => ts[0],
        _ => unreachable!("a period aggregate admits datetime bars only"), // LCOV_EXCL_LINE
    }
}
