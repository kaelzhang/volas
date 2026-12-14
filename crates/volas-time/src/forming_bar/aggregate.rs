use volas_core::materialization::{index_allocated_bytes, MemoryReservation};
use volas_core::{
    AdmittedPlan, BufferKind, CombineOp, DataFrame, IndexKind, MaterializationPlan, MemoryBudget,
    PlanSlot, Result, RowGroups, Tz, VolasError,
};

use crate::agg::AggSpec;
use crate::fold_input::{single_row_slice, AdmittedAppend, AdmittedBar, CheckpointFold, FoldLayout};
use crate::fold_plan::{
    frame_output_floor, row_positions, words, FrameFold, FrameFoldError, GridLabels, ROLE,
};
use crate::time_frame::{period_key, TimeFrame};

use super::{check_row_i64, check_tz_awareness, last_timestamp, FoldOutcome, FormingBar, FormingState};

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
        let mut total = self.current.allocated_bytes();
        total = total.saturating_add(
            (self.ops.capacity() as u128)
                .saturating_mul(std::mem::size_of::<(usize, usize, CombineOp)>() as u128),
        );
        total.saturating_add(self.checkpoint.retained_bytes())
    }

    /// Conservative upper bound on [`Self::retained_bytes`] after folding one
    /// incoming 1-row `bar` into this running aggregate.
    pub(crate) fn step_upper_bytes(&self, bar: &DataFrame) -> u128 {
        let width = bar.width() as u128;
        self.retained_bytes()
            .saturating_mul(2)
            .saturating_add(bar.allocated_bytes().saturating_mul(2))
            .saturating_add(width.saturating_mul(576))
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

/// Conservative upper bound on `dst.allocated_bytes()` after appending `incoming`
/// (covering geometric doubling, CoW splits of shared columns, and validity
/// bitmap materialization).
pub(crate) fn frame_append_upper_bytes(dst: &DataFrame, incoming: &DataFrame) -> u128 {
    let new_n = dst.height().saturating_add(incoming.height()).max(4) as u128;
    let width = dst.width() as u128;
    let bitmap_upper = new_n.div_ceil(64).saturating_mul(16);
    let min_fixed = new_n.saturating_mul(8);
    let dst_cols_sum: u128 = dst
        .columns()
        .iter()
        .fold(0u128, |acc, col| acc.saturating_add(col.allocated_bytes()));
    let dst_total = dst_cols_sum.saturating_add(index_allocated_bytes(dst.index()));
    let inc_cols_sum: u128 = incoming
        .columns()
        .iter()
        .fold(0u128, |acc, col| acc.saturating_add(col.allocated_bytes()));
    let inc_total = inc_cols_sum.saturating_add(index_allocated_bytes(incoming.index()));
    dst_total
        .saturating_mul(2)
        .max(width.saturating_add(1).saturating_mul(min_fixed))
        .saturating_add(inc_total.saturating_mul(2))
        .saturating_add(width.saturating_mul(bitmap_upper.saturating_add(64)))
}

impl FormingBar {
    /// Single admit-before-publish reservation owner for [`FormingBar`].
    ///
    /// Admits `upper_bytes` on `budget` before running `op`, then infallibly
    /// shrinks the reservation to `self.retained_bytes()`. On any error from
    /// admission or `op`, `self.reservation` and `budget.committed()` are
    /// restored unchanged (including when `self` was untracked or tracked on a
    /// different budget).
    pub(super) fn with_atomic_reservation<R>(
        &mut self,
        budget: &mut MemoryBudget,
        rows: usize,
        upper_bytes: u128,
        role: &'static str,
        op: impl FnOnce(&mut Self, &mut MemoryBudget) -> Result<R>,
    ) -> Result<R> {
        if self.reservation.is_tracked_by(budget) {
            let prev_bytes = self.reservation.bytes();
            if upper_bytes > prev_bytes {
                self.reservation
                    .try_resize(budget, rows, upper_bytes, role)?;
            }
            match budget.transient(|scope| op(self, scope)) {
                Ok(out) => {
                    let final_bytes = self.retained_bytes();
                    debug_assert!(
                        final_bytes <= self.reservation.bytes(),
                        "FormingBar retained_bytes ({final_bytes}) exceeded pre-admitted upper bound ({})",
                        self.reservation.bytes()
                    );
                    self.reservation.shrink_to(final_bytes);
                    Ok(out)
                }
                Err(err) => {
                    self.reservation.shrink_to(prev_bytes);
                    Err(err)
                }
            }
        } else {
            let mut next_res = MemoryReservation::try_reserve(budget, rows, upper_bytes, role)?;
            match budget.transient(|scope| op(self, scope)) {
                Ok(out) => {
                    let final_bytes = self.retained_bytes();
                    debug_assert!(
                        final_bytes <= next_res.bytes(),
                        "FormingBar retained_bytes ({final_bytes}) exceeded pre-admitted upper bound ({})",
                        next_res.bytes()
                    );
                    next_res.shrink_to(final_bytes);
                    self.reservation = next_res;
                    Ok(out)
                }
                Err(err) => {
                    drop(next_res);
                    Err(err)
                }
            }
        }
    }

    /// Admit `next_state`'s exact retained bytes on `budget` before publishing it.
    pub(super) fn commit_state(
        &mut self,
        next_state: FormingState,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let rows = next_state.rows();
        let after = next_state.retained_bytes();
        self.with_atomic_reservation(budget, rows, after, "forming bar", |this, _| {
            this.state = next_state;
            Ok(())
        })
    }

    /// Conservative upper bound on [`Self::retained_bytes`] after folding one
    /// incoming 1-row `incoming` bar into this forming bar.
    pub(crate) fn in_place_step_upper_bytes(&self, incoming: &DataFrame) -> u128 {
        match &self.state {
            FormingState::Open {
                bars, aggregate, ..
            } => {
                let bars_upper = frame_append_upper_bytes(bars, incoming);
                let agg_upper = match aggregate {
                    Some(agg) => agg.step_upper_bytes(incoming),
                    None => {
                        let width = bars.width() as u128;
                        let ops_bytes = width
                            .saturating_mul(std::mem::size_of::<(usize, usize, CombineOp)>() as u128);
                        bars.allocated_bytes()
                            .saturating_mul(2)
                            .saturating_add(incoming.allocated_bytes().saturating_mul(3))
                            .saturating_add(ops_bytes)
                            .saturating_add(width.saturating_mul(1536))
                            .saturating_add(256)
                    }
                };
                bars_upper.saturating_add(agg_upper)
            }
            FormingState::EmptySeed(_) | FormingState::Unseeded => {
                let width = incoming.width() as u128;
                let ops_bytes = width
                    .saturating_mul(std::mem::size_of::<(usize, usize, CombineOp)>() as u128);
                incoming
                    .allocated_bytes()
                    .saturating_mul(4)
                    .saturating_add(ops_bytes)
                    .saturating_add(width.saturating_mul(1536))
                    .saturating_add(256)
            }
        }
    }

    pub(super) fn fold_bar_in_place(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
        on_rollover: impl FnOnce(&DataFrame, &mut MemoryBudget) -> Result<()>,
    ) -> Result<FoldOutcome> {
        budget.transient(|scope| {
            if row >= bar.height() {
                self.validate_fine_bar(bar, scope)?;
                volas_core::bounds::check_pos(row, bar.height(), "forming bar row")?;
            }
            let single = single_row_slice(bar, row, scope)?;
            if !matches!(self.state, FormingState::Open { .. }) {
                scope.mark_transient();
                let (next_state, new_row) =
                    self.stage_first_bar_inner(&single, None, scope, check_i64)?;
                self.state = next_state;
                drop(single);
                return Ok(FoldOutcome::Updated {
                    row: new_row,
                    replaced_last_fine: false,
                });
            }
            let FormingState::Open {
                bars: open_bars,
                key: open_key,
                aggregate,
                layout: held_layout,
            } = &self.state
            else {
                unreachable!("checked Open above");
            };
            let open_key = *open_key;
            let has_aggregate = aggregate.is_some();
            let tz = open_bars.index().tz();
            let last_ts = last_timestamp(open_bars)?;
            let mut layout = held_layout.clone();
            let admitted = FoldLayout::admit_cached(
                &mut layout,
                open_bars,
                &single,
                |n| self.spec.op_for(n),
                self.spec.reduction_options(),
                scope,
            )?;
            scope.mark_transient();
            let proof = admitted.bar()?;
            let timed = TimedBar::new(&proof, self.time_frame, &tz)?;
            let key = timed.key();
            let out = if key > open_key && timed.timestamp() > last_ts {
                let (next_state, new_row) =
                    self.stage_rollover(&proof, &timed, scope, check_i64, on_rollover)?;
                self.state = next_state;
                FoldOutcome::RolledOver {
                    closed_key: open_key,
                    new_row,
                }
            } else if key != open_key {
                return Err(VolasError::Value(
                    "period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp"
                        .into(),
                ));
            } else if !has_aggregate && timed.timestamp() == last_ts {
                let mut corrected = open_bars.try_clone()?;
                let append = proof.prepare_append(&mut corrected)?;
                let replaced_last_fine = append.replaces();
                append.reserve(scope)?.land();
                let agg = RunningAggregate::new_in_budget(
                    &corrected,
                    &self.spec,
                    self.time_frame,
                    &tz,
                    scope,
                )?;
                let out_row = agg.current().try_clone()?;
                check_row_i64(&out_row, check_i64)?;
                self.state = FormingState::Open {
                    bars: corrected,
                    key: open_key,
                    aggregate: Some(agg),
                    layout: None,
                };
                FoldOutcome::Updated {
                    row: out_row,
                    replaced_last_fine,
                }
            } else {
                let FormingState::Open {
                    bars: open_bars,
                    aggregate,
                    ..
                } = &mut self.state
                else {
                    unreachable!("checked Open above");
                };
                let mut new_agg = if aggregate.is_none() {
                    Some(RunningAggregate::new_in_budget(
                        open_bars,
                        &self.spec,
                        self.time_frame,
                        &tz,
                        scope,
                    )?)
                } else {
                    None
                };
                let target_agg = new_agg
                    .as_mut()
                    .or(aggregate.as_mut())
                    .expect("initialized above");
                let append = proof.prepare_append(open_bars)?;
                let replaced_last_fine = append.replaces();
                let out_row =
                    target_agg.publish_bar_checked(append, &timed, last_ts, scope, check_i64)?;
                if let Some(agg) = new_agg {
                    *aggregate = Some(agg);
                }
                FoldOutcome::Updated {
                    row: out_row,
                    replaced_last_fine,
                }
            };
            drop(admitted);
            self.set_layout(layout);
            drop(single);
            Ok(out)
        })
    }

    pub(super) fn stage_rollover(
        &self,
        proof: &AdmittedBar<'_, '_>,
        timed: &TimedBar<'_, '_, '_, '_>,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
        on_rollover: impl FnOnce(&DataFrame, &mut MemoryBudget) -> Result<()>,
    ) -> Result<(FormingState, DataFrame)> {
        let (index_name, prev_row) = match &self.state {
            FormingState::Open {
                bars, aggregate, ..
            } => (
                bars.index().name(),
                aggregate.as_ref().map(RunningAggregate::current),
            ),
            _ => unreachable!("rollover requires an open period"),
        };
        let mut scope = budget.scope();
        let (next_open, new_row, next_agg) =
            materialize_new_period(proof, timed, index_name, &mut scope)?;
        check_row_i64(&new_row, check_i64)?;
        if let Some(prev_row) = prev_row {
            on_rollover(prev_row, &mut scope)?;
        }
        scope.commit();
        let next_state = FormingState::Open {
            bars: next_open,
            key: timed.key(),
            aggregate: Some(next_agg),
            layout: None,
        };
        Ok((next_state, new_row))
    }
}
