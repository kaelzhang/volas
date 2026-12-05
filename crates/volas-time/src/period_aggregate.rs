//! The running aggregate and its before-last checkpoint. Only the latest fine
//! bar can be revised, so even min/max need just this checkpoint, not a tree.

use std::borrow::Cow;
use volas_core::{
    AdmittedBar, AdmittedPlan, CombineOp, DataFrame, FoldLayout, IndexKind,
    MaterializationPlan, MemoryBudget, PlanSlot, Result, RowGroups, Tz, VolasError,
};

use crate::{AggSpec, OpenPeriod, TimeFrame};
use crate::cumulate::{aggregate_period_named, period_key};
use crate::fold_plan::{row_positions, words, FrameFold, GridLabels, ROLE};

/// The aggregate of an open period, plus the aggregate excluding its latest bar.
/// Kept separately from the raw [`OpenPeriod`] value: writes or schema changes
/// rebuild this state from that value; ordinary appends and re-sends reuse it.
#[derive(Clone)]
pub struct PeriodAggregate {
    current: DataFrame,
    before_last: DataFrame,
    has_before: bool,
    ops: Vec<(usize, usize, CombineOp)>,
    missing: Vec<bool>,
    before_missing: Vec<bool>,
    tf: TimeFrame,
    last_ts: i64,
    layouts: Option<(FoldLayout, FoldLayout)>,
}

enum Publication<'a> {
    Checkpoint,
    Fold(&'a mut DataFrame),
    Refold(&'a mut DataFrame),
}

/// All buffers for the current aggregate and the before-last checkpoint.
pub(crate) struct PeriodPlan<'g, 's> {
    bars: &'s DataFrame,
    positions: &'g [usize],
    current: FrameFold<'g, 's>,
    before: Option<FrameFold<'g, 's>>,
    index: GridLabels<'g>,
    ops: PlanSlot,
    missing: PlanSlot,
    before_missing: PlanSlot,
}

impl<'g, 's> PeriodPlan<'g, 's> {
    pub(crate) fn new(
        mat: &mut MaterializationPlan,
        bars: &'s DataFrame,
        positions: &'g [usize],
        key: &'g [i64; 1],
        spec: &AggSpec,
    ) -> Result<Self> {
        let groups = RowGroups::single(positions, bars.height()).map_err(|(_, e)| e)?;
        let current = FrameFold::new(mat, bars, groups, spec, 0, 0..0)?;
        let before = if positions.len() > 1 {
            let groups = RowGroups::single(&positions[..positions.len() - 1], bars.height()).map_err(|(_, e)| e)?;
            Some(FrameFold::new(mat, bars, groups, spec, 0, 0..0)?)
        } else {
            None
        };
        Ok(Self {
            bars, positions, current, before,
            index: GridLabels::new(mat, key, 1),
            ops: words::<(usize, usize, CombineOp)>(mat, bars.width()),
            missing: words::<bool>(mat, bars.width()),
            before_missing: words::<bool>(mat, bars.width()),
        })
    }

    pub(crate) fn execute(
        self, admitted: &mut AdmittedPlan, spec: &AggSpec, tf: TimeFrame, tz: &Tz,
        last_ts: i64,
    ) -> Result<PeriodAggregate> {
        let width = self.bars.width();
        let index = self.index.execute(self.bars.index().name(), tz, admitted)?;
        let current = self.current.execute(index, admitted)?;
        let has_before = self.before.is_some();
        let before_last = match self.before {
            Some(plan) => plan.execute((**current.index()).clone(), admitted)?,
            None => current.clone(),
        };
        let mut ops = admitted.alloc_vec(self.ops, width)?;
        ops.extend(self.bars.names().iter().enumerate().map(|(i, name)| (i, i, spec.agg_for(name).as_combine_op())));
        let mut before_missing = admitted.alloc_vec(self.before_missing, width)?;
        let mut missing = admitted.alloc_vec(self.missing, width)?;
        let (&last, prefix) = self.positions.split_last().expect("a period has a fine bar");
        for col in self.bars.columns() {
            let before = prefix.iter().any(|&i| col.is_missing_input(i));
            before_missing.push(before);
            missing.push(before || col.is_missing_input(last));
        }
        Ok(PeriodAggregate { current, before_last, has_before, ops, missing, before_missing, tf, last_ts, layouts: None })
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
        let aggregate = plan.execute(&mut admitted, spec, tf, tz, open.last_ts())?;
        admitted.finish();
        Ok(aggregate)
    }

    /// Publish a first period row and retain its aggregate without admitting or
    /// reducing the same fine bar a second time.
    pub fn start(target: &mut DataFrame, timed: &crate::TimedBar<'_, '_, '_, '_>) -> Result<Self> {
        let current = timed.start(target)?;
        Ok(Self::from_current(current, timed))
    }

    pub(crate) fn from_current(current: DataFrame, timed: &crate::TimedBar<'_, '_, '_, '_>) -> Self {
        let bar = timed.bar();
        let before_last = current.clone();
        let ops = (0..bar.rows().width()).map(|i| (i, i, bar.operation(i).expect("an admitted bar covers its complete schema"))).collect();
        let missing = bar.rows().columns().iter().map(|c| c.is_missing_input(0)).collect();
        Self { current, before_last, has_before: false, ops, missing,
            before_missing: vec![false; bar.rows().width()], tf: timed.time_frame(), last_ts: timed.timestamp(), layouts: None }
    }

    /// The aggregate row, labelled on the frame's grid.
    pub fn current(&self) -> &DataFrame {
        &self.current
    }

    /// The checkpoint a proposed push continues, without changing either one.
    /// A destination frame validates this prefix and the incoming bar together
    /// before the push is committed; a first-bar correction has no prefix.
    pub fn prefix(&self, resent: bool) -> Option<&DataFrame> {
        if !resent { Some(&self.current) }
        else if self.has_before { Some(&self.before_last) }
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
    pub fn check_restart<'a, 'r>(&'a mut self, bar: &'r DataFrame, spec: &AggSpec) -> Result<PeriodRestart<'a, 'r>> {
        let bars = self.admit_bar(bar)?;
        if self.current.names().iter().zip(&self.ops).any(|(name, &(_, _, op))| spec.agg_for(name).as_combine_op() != op) {
            return Err(VolasError::Value("period aggregate restart must keep its aggregation spec".into()));
        }
        let (_, tz) = self.grid();
        let current = aggregate_period_named(&bars, spec, self.tf, tz, self.current.index().name())?;
        if timestamp_at(&current) <= timestamp_at(&self.current) {
            return Err(VolasError::Value("period aggregate restart requires a later period".into()));
        }
        Ok(PeriodRestart { aggregate: self, current, bars })
    }

    /// Start a later period on the same grid and aggregation spec. The source
    /// and the newly reduced destination row both retain the schema proof.
    /// A changed bar schema is rejected before the destination is appended to.
    pub fn restart_bar(&mut self, target: &mut DataFrame, timed: &crate::TimedBar<'_, '_, '_, '_>) -> Result<()> {
        if timed.time_frame() != self.tf || timed.zone() != self.grid().1 || timed.key() <= self.grid().0 {
            return Err(VolasError::Value("period aggregate restart requires a later period on the same grid".into()));
        }
        if !self.layouts.as_ref().is_some_and(|(layout, _)| timed.bar().accepts(layout)) {
            let bar = timed.bar();
            let rows = bar.rows();
            if rows.names() != self.current.names() {
                return Err(VolasError::Shape("period aggregate restart must keep its column names and order".into()));
            }
            if rows.columns().iter().zip(self.current.columns()).any(|(a, b)| a.dtype() != b.dtype()) {
                return Err(VolasError::DType("period aggregate restart must keep its column dtypes".into()));
            }
            Self::check_operations(&self.ops, bar)?;
        }
        let current = timed.start_named(target, self.current.index().name().map(str::to_owned))?;
        self.restart(current, timed.bar().rows());
        Ok(())
    }

    /// Consume a schema-admitted bar. The period key was computed by the time
    /// owner once; cached projected layouts inherit the same source proof.
    pub fn push_bar(&mut self, timed: &crate::OpenBar<'_, '_, '_, '_, '_>) -> Result<()> {
        self.publish_bar(timed, Publication::Checkpoint).map(|_| ())
    }

    fn check_open_bar(&self, timed: &crate::OpenBar<'_, '_, '_, '_, '_>) -> Result<()> {
        if timed.time_frame() != self.tf || timed.zone() != self.grid().1 || timed.key() != self.grid().0 || timed.previous() != self.last_ts {
            return Err(VolasError::Value("period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp".into()));
        }
        Ok(())
    }

    fn publish_bar(&mut self, timed: &crate::OpenBar<'_, '_, '_, '_, '_>, publication: Publication<'_>) -> Result<bool> {
        self.check_open_bar(timed)?;
        let bar = timed.bar();
        let timestamp = timed.timestamp();
        let resent = timed.replaces();
        let missing = if resent { &self.before_missing } else { &self.missing };
        let ops = &self.ops;
        let plan = bar.prepare_checkpoint(&mut self.current, &mut self.before_last, &mut self.layouts, missing, resent, || Self::check_operations(ops, bar))?;
        match publication {
            Publication::Checkpoint => plan.land(self.has_before)?,
            Publication::Refold(target) => plan.refold(target, self.has_before)?,
            Publication::Fold(target) => {
                if !plan.fold(target, self.has_before)? { return Ok(false); }
            }
        }
        if resent && !self.has_before {
            for (missing, col) in self.missing.iter_mut().zip(bar.rows().columns()) { *missing = col.is_missing_input(0); }
        } else {
            if resent { self.missing.copy_from_slice(&self.before_missing); }
            else { self.before_missing.copy_from_slice(&self.missing); self.has_before = true; }
            for (missing, col) in self.missing.iter_mut().zip(bar.rows().columns()) { *missing |= col.is_missing_input(0); }
        }
        self.last_ts = timestamp;
        Ok(true)
    }

    /// Commit an incremental displayed fold and its checkpoints together. A
    /// re-send uses the full reduction. `false` means the display committed but
    /// the raw reduction was deferred, so the aggregate must be discarded.
    pub fn fold_bar(&mut self, target: &mut DataFrame, timed: &crate::OpenBar<'_, '_, '_, '_, '_>) -> Result<bool> {
        self.publish_bar(timed, Publication::Fold(target))
    }

    /// Validate a proposed aggregate against its displayed destination before
    /// any checkpoint changes, then publish without repeating position checks.
    pub fn refold_bar(&mut self, target: &mut DataFrame, timed: &crate::OpenBar<'_, '_, '_, '_, '_>) -> Result<()> {
        self.publish_bar(timed, Publication::Refold(target)).map(|_| ())
    }

    fn check_operations(ops: &[(usize, usize, CombineOp)], bar: &AdmittedBar<'_, '_>) -> Result<()> {
        if ops.iter().any(|&(_, from, op)| bar.operation(from) != Some(op)) {
            return Err(VolasError::Value("period aggregate bar must keep its aggregation spec".into()));
        }
        Ok(())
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
        self.current.admit_data_rows(bar)
    }

    /// Start a new period from its already reduced first bar. The admitted bar
    /// has the same schema, so keep the fold plan and checkpoint buffers. The
    /// previous prefix becomes relevant only after the next distinct bar, when
    /// `push` overwrites it with this new period's first aggregate.
    fn restart(&mut self, current: DataFrame, bar: &DataFrame) {
        self.current = current;
        self.layouts = None;
        self.has_before = false;
        self.last_ts = timestamp_at(bar);
        for (missing, col) in self.missing.iter_mut().zip(bar.columns()) { *missing = col.is_missing_input(0); }
    }

    /// Take one admitted complete bar of this period. Validation precedes every
    /// write, including the checkpoint, so an overflowing correction changes
    /// neither aggregate. Work is O(columns), with buffers reused after warm-up.
    pub(crate) fn push_admitted(&mut self, bar: &DataFrame, resent: bool, timestamp: i64) -> Result<()> {
        if resent && !self.has_before {
            self.current.refold_forming_row(0, bar, &self.ops)?;
            for (missing, col) in self.missing.iter_mut().zip(bar.columns()) { *missing = col.is_missing_input(0); }
            self.last_ts = timestamp;
            return Ok(());
        }
        let missing = if resent { &self.before_missing } else { &self.missing };
        self.current.fold_with_checkpoint(&mut self.before_last, bar, &self.ops, missing, resent)?;
        if resent {
            self.missing.copy_from_slice(&self.before_missing);
        } else {
            self.before_missing.copy_from_slice(&self.missing);
            self.has_before = true;
        }
        for (missing, col) in self.missing.iter_mut().zip(bar.columns()) { *missing |= col.is_missing_input(0); }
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
pub struct PeriodRestart<'a, 'r> {
    aggregate: &'a mut PeriodAggregate,
    current: DataFrame,
    bars: Cow<'r, DataFrame>,
}
impl PeriodRestart<'_, '_> {
    /// The admitted coarse row before either frame or aggregate is changed.
    pub fn current(&self) -> &DataFrame { &self.current }
    /// Publish the restart after its checked row has been accepted by the caller.
    pub fn land(self) { self.aggregate.restart(self.current, &self.bars); }
}

fn timestamp_at(frame: &DataFrame) -> i64 {
    match frame.index().kind() {
        IndexKind::Datetime(ts, _) => ts[0],
        _ => unreachable!("a period aggregate admits datetime bars only"), // LCOV_EXCL_LINE
    }
}
