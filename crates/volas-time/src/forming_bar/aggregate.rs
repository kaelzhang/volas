use volas_core::materialization::{capacity_overflow, MemoryReservation};
use volas_core::{
    AdmittedPlan, BufferKind, CombineOp, DataFrame, IndexKind, MaterializationPlan, MemoryBudget,
    PlanSlot, Result, RowGroups, Tz, VolasError,
};

use crate::agg::AggSpec;
use crate::fold_input::{single_row_slice, AdmittedBar, CheckpointFold, FoldLayout, RowLanding};
use crate::fold_plan::{
    frame_output_floor, row_positions, words, FrameFold, FrameFoldError, GridLabels, ROLE,
};
use crate::time_frame::{period_key, require_datetime, TimeFrame};

use super::{check_row_i64, check_tz_awareness, last_timestamp, FoldOutcome, FormingBar, FormingState};

pub(super) const FORMING_ROLE: &str = "forming bar";

/// The running aggregate and checkpoint for an open period.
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute(
        self,
        admitted: &mut AdmittedPlan,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
        last_ts: i64,
        layout: Option<&FoldLayout>,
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
        let operation = |name: &str| spec.op_for(name);
        let options = spec.reduction_options();
        let checkpoint = match layout.filter(|layout| layout.applies_to(self.bars, operation, options)) {
            Some(layout) => layout.seed_checkpoint(self.bars, self.positions, budget)?,
            None => FoldLayout::new_in_budget(self.bars, operation, options, budget)?
                .seed_checkpoint(self.bars, self.positions, budget)?,
        };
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
        let (ts, zone) = require_datetime(
            bar.rows().index(), false, "a timed bar requires a DatetimeIndex",
        )?;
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
        layout: Option<&FoldLayout>,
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
        let aggregate = plan.execute(&mut admitted, spec, tf, tz, last_ts, layout, &mut scope)?;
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

    pub(super) fn layout(&self) -> &FoldLayout {
        &self.checkpoint.layout
    }

    fn ops_bytes(&self) -> u128 {
        self.ops.capacity() as u128 * size_of::<(usize, usize, CombineOp)>() as u128
    }

    pub(super) fn state_bytes(&self, other: Option<&Self>) -> u128 {
        self.ops_bytes() + other.map_or(0, Self::ops_bytes)
            + self.checkpoint.coexisting_bytes(other.map(|aggregate| &aggregate.checkpoint))
    }

    pub(super) fn try_stage(&self, budget: &mut volas_core::BudgetScope<'_>) -> Result<Self> {
        budget.charge_persistent(self.ops.len(), self.ops_bytes(), FORMING_ROLE)?;
        let mut ops = volas_core::reserve_rows(self.ops.capacity(), "forming operations")?;
        ops.extend_from_slice(&self.ops);
        Ok(Self {
            current: clone_frame(&self.current, budget, "frame columns")?,
            ops,
            checkpoint: self.checkpoint.clone(),
            tf: self.tf,
            last_ts: self.last_ts,
        })
    }

    pub(super) fn publish_bar_checked<E: From<VolasError>>(
        &mut self,
        append: RowLanding<'_, '_>,
        timed: &TimedBar<'_, '_, '_, '_>,
        previous: i64,
        budget: &mut MemoryBudget,
        mut landing: CheckpointLanding<'_, E>,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> std::result::Result<DataFrame, E> {
        if timed.tf != self.tf
            || timed.tz != self.grid().1
            || timed.key != self.grid().0
            || previous != self.last_ts
        {
            return Err(period_order_error().into());
        }
        let timestamp = timed.timestamp;
        let replaces = append.replaces();
        let row_buf_bytes = self.current.width() as u128 * size_of::<volas_core::Column>() as u128;
        let mut scope = budget.scope();
        scope.charge_persistent(self.current.width(), row_buf_bytes, "frame columns")?;
        let row_buf = volas_core::reserve_rows(self.current.width(), "frame columns")?;
        scope.mark_transient();
        let publishes = landing.publishes();
        if let CheckpointLanding::Reserved(account, _) = &mut landing {
            account.fixed += self.ops_bytes();
        }
        let (raw_peak, raw_retained) = append.quote(&mut scope)?;
        let plan = timed.bar.prepare_checkpoint(
            &mut self.current,
            &self.ops,
            &mut self.checkpoint,
            replaces,
        )?;
        let raw = plan.land_checked(
            &mut scope,
            raw_peak,
            |budget| {
                let mut scope = budget.scope();
                let mut prepared = append.prepare(&mut scope)?;
                prepared.retain_prepared_charge();
                let used = scope.added_bytes();
                scope.charge_persistent(1, raw_peak.saturating_sub(used), ROLE)?;
                scope.commit();
                Ok((prepared, raw_retained))
            },
            landing,
            check_i64,
        )?;
        raw.land();
        self.last_ts = timestamp;
        if publishes {
            scope.commit();
        }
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
        )?;
    let new_row = clone_frame(&current, &mut scope, "frame columns")?;
    let next_agg = RunningAggregate::from_current(current, timed, &mut scope)?;
    admitted.finish();
    scope.commit();
    Ok((next_open, new_row, next_agg))
}

pub(crate) fn clone_frame(
    frame: &DataFrame,
    budget: &mut volas_core::BudgetScope<'_>,
    role: &'static str,
) -> Result<DataFrame> {
    let width = frame.width();
    budget.charge_persistent(width, width as u128 * size_of::<volas_core::Column>() as u128, role)?;
    frame.try_clone()
}

pub(crate) struct FoldAccount<'a> {
    pub(crate) reservation: &'a mut MemoryReservation,
    pub(crate) resident: u128,
    pub(crate) fixed: u128,
    pub(crate) rows: usize,
}

pub(super) fn period_order_error() -> VolasError {
    VolasError::Value(
        "period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp".into(),
    )
}

pub(crate) type RowPublisher<'a, E> = &'a mut dyn FnMut(&DataFrame, &mut MemoryBudget) -> std::result::Result<(), E>;
type BatchPublisher<'a, E> = &'a mut dyn FnMut(&DataFrame, bool, &mut MemoryBudget) -> std::result::Result<(), E>;

pub(crate) enum CheckpointLanding<'a, E> {
    Draft,
    Reserved(FoldAccount<'a>, Option<RowPublisher<'a, E>>),
}

impl<E> CheckpointLanding<'_, E> {
    pub(crate) fn publishes(&self) -> bool {
        matches!(self, Self::Reserved(_, Some(_)))
    }

    fn retains_enclosing_plan(&self) -> bool {
        matches!(self, Self::Draft) || self.publishes()
    }
}

enum FoldLanding<'a, E> {
    Forming,
    Draft,
    Batch(BatchPublisher<'a, E>),
    Cumulator {
        reservation: &'a mut MemoryReservation,
        closed: &'a mut Option<DataFrame>,
    },
}

impl FormingBar {
    pub(super) fn reserve_state(
        &mut self, budget: &mut MemoryBudget, rows: usize, after: u128, peak: u128,
    ) -> Result<()> {
        let stage = self.reservation.stage_growth(budget, rows, peak, FORMING_ROLE)?;
        self.reservation.commit_stage(stage, after, rows, FORMING_ROLE)
    }

    /// Fund the old and proposed state through the publication callback.
    pub(super) fn publish_state_checked<E: From<VolasError>>(
        &mut self,
        next: FormingState,
        output: Option<&DataFrame>,
        budget: &mut MemoryBudget,
        publish: impl FnOnce(&mut MemoryBudget) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let rows = next.rows();
        let peak = self.state.allocation_bytes(Some(&next), output, budget)?;
        let retained = next.allocation_bytes(None, None, budget)?;
        let mut scope = budget.scope();
        let stage = self.reservation.stage_growth(&mut scope, rows, peak, FORMING_ROLE)?;
        let settlement = self.reservation.preflight_stage(stage, retained, rows, FORMING_ROLE)?;
        publish(&mut scope)?;
        settlement.publish();
        self.state = next;
        scope.commit();
        Ok(())
    }

    pub(super) fn fold_single(
        &mut self,
        bar: &DataFrame,
        row: usize,
        grid: Option<(&Tz, Option<&str>)>,
        rollover_only: bool,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.fold_one(bar, row, grid, rollover_only, FoldLanding::Forming, budget, check_i64)
    }

    pub(crate) fn fold_cumulated(
        &mut self,
        bar: &DataFrame,
        reservation: &mut MemoryReservation,
        closed: &mut Option<DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.fold_one(
            bar, 0, None, false, FoldLanding::Cumulator { reservation, closed }, budget,
            &mut |_, _| Ok(()),
        ).map(drop)
    }

    pub(super) fn fold_staged(
        &mut self,
        bar: &DataFrame,
        row: usize,
        grid: (&Tz, Option<&str>),
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.fold_one(bar, row, Some(grid), false, FoldLanding::Draft, budget, check_i64)
    }

    pub(super) fn fold_single_into<E: From<VolasError>>(
        &mut self,
        bar: &DataFrame,
        grid: (&Tz, Option<&str>),
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
        publish: BatchPublisher<'_, E>,
    ) -> std::result::Result<(), E> {
        self.fold_one(bar, 0, Some(grid), false, FoldLanding::Batch(publish), budget, check_i64)
            .map(drop)
    }

    fn publish_fold_state<E: From<VolasError>>(
        &mut self,
        next: FormingState,
        (row, replaces): (&DataFrame, bool),
        landing: FoldLanding<'_, E>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), E> {
        match landing {
            FoldLanding::Draft => {}
            FoldLanding::Cumulator { reservation, closed } => {
                let previous = if replaces { None } else { self.current_row() };
                crate::cumulate::publish_cumulation(
                    closed, previous.map(std::borrow::Cow::Borrowed), &next, Some(&self.state),
                    reservation, budget,
                )?;
            }
            FoldLanding::Forming => {
                return self.publish_state_checked(next, Some(row), budget, |_| Ok(()));
            }
            FoldLanding::Batch(publish) => {
                return self.publish_state_checked(next, Some(row), budget, |scope| {
                    publish(row, replaces, scope)
                });
            }
        }
        self.state = next;
        Ok(())
    }

    /// Resolve the grid and schema once, then carry the admitted bar to its landing.
    #[allow(clippy::too_many_arguments)]
    fn fold_one<E: From<VolasError>>(
        &mut self,
        bar: &DataFrame,
        row: usize,
        grid: Option<(&Tz, Option<&str>)>,
        rollover_only: bool,
        landing: FoldLanding<'_, E>,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> std::result::Result<FoldOutcome, E> {
        let (resident, closed_bytes, covered) = match &landing {
            FoldLanding::Cumulator { reservation, closed } => {
                let resident = self.state.allocation_bytes(None, closed.iter(), budget)?;
                let closed_bytes = DataFrame::allocated_union_bytes_in_budget(closed.iter(), budget)?;
                let covered = reservation.covered_bytes(budget);
                (resident, closed_bytes, covered)
            }
            FoldLanding::Forming | FoldLanding::Batch(_) => {
                let resident = self.state.allocation_bytes(None, None, budget)?;
                let covered = self.reservation.covered_bytes(budget);
                (resident, 0, covered)
            }
            FoldLanding::Draft => (0, 0, 0),
        };
        let untracked_resident = resident.saturating_sub(covered);
        let mut scope = budget.scope();
        if row >= bar.height() {
            self.validate_fine_bar(bar, &mut scope)?;
            volas_core::bounds::check_pos(row, bar.height(), "forming bar row")?;
        }
        let single = single_row_slice(bar, row, &mut scope)?;
        let FormingState::Open {
            bars, key: open_key, aggregate,
        } = &self.state else {
            scope.charge_persistent(1, untracked_resident, FORMING_ROLE)?;
            scope.mark_transient();
            let (next_state, new_row) =
                self.stage_first_bar_inner(&single, grid, &mut scope, check_i64)?;
            drop(single);
            drop(scope);
            self.publish_fold_state(next_state, (&new_row, false), landing, budget)?;
            return Ok(FoldOutcome::Updated { row: new_row, replaced_last_fine: false });
        };

        let open_key = *open_key;
        let tz = bars.index().tz();
        let last_ts = last_timestamp(bars)?;
        let mut layout = aggregate.as_ref().map(|agg| agg.layout().clone());
        let admitted = FoldLayout::admit_cached(
            &mut layout, bars, &single, |n| self.spec.op_for(n),
            self.spec.reduction_options(), &mut scope,
        )?;
        scope.mark_transient();
        let proof = admitted.bar()?;
        let timed = TimedBar::new(&proof, self.time_frame, &tz)?;
        let later = timed.key() > open_key && timed.timestamp() > last_ts;
        if rollover_only && !later {
            return Err(VolasError::Value(
                "period aggregate restart requires a later period on the same grid".into(),
            ).into());
        }
        if later {
            scope.charge_persistent(1, untracked_resident, FORMING_ROLE)?;
            let index_name = bars.index().name();
            let (next_open, new_row, next_agg) =
                materialize_new_period(&proof, &timed, index_name, &mut scope)?;
            check_row_i64(&new_row, check_i64)?;
            let next_state = FormingState::Open {
                bars: next_open, key: timed.key(), aggregate: Some(next_agg),
            };
            drop(admitted);
            drop(single);
            drop(scope);
            self.publish_fold_state(next_state, (&new_row, false), landing, budget)?;
            return Ok(FoldOutcome::RolledOver { closed_key: open_key, new_row });
        }
        if timed.key() != open_key {
            return Err(period_order_error().into());
        }
        if aggregate.is_none() {
            scope.charge_persistent(bars.height(), untracked_resident, FORMING_ROLE)?;
            // A derived or restored period has no checkpoint yet. Seed from the
            // corrected raw bars so a resend does not reduce the displaced row.
            let mut corrected = clone_frame(bars, &mut scope, "frame columns")?;
            let append = proof.prepare_append(&mut corrected)?;
            let replaced_last_fine = append.replaces();
            let (agg, out_row) = if replaced_last_fine {
                append.prepare(&mut scope)?.land();
                let agg = RunningAggregate::new_in_budget(
                    &corrected, &self.spec, self.time_frame, &tz, Some(proof.layout()), &mut scope,
                )?;
                let out = clone_frame(agg.current(), &mut scope, "frame columns")?;
                check_row_i64(&out, check_i64)?;
                (agg, out)
            } else {
                let mut agg = RunningAggregate::new_in_budget(
                    bars, &self.spec, self.time_frame, &tz, Some(proof.layout()), &mut scope,
                )?;
                let out = agg.publish_bar_checked(
                    append, &timed, last_ts, &mut scope, CheckpointLanding::<E>::Draft, check_i64,
                )?;
                (agg, out)
            };
            let next_state = FormingState::Open {
                bars: corrected, key: open_key, aggregate: Some(agg),
            };
            drop(admitted);
            drop(single);
            drop(scope);
            self.publish_fold_state(next_state, (&out_row, true), landing, budget)?;
            return Ok(FoldOutcome::Updated { row: out_row, replaced_last_fine });
        }

        let FormingState::Open { bars, aggregate, .. } = &mut self.state else {
            unreachable!("same-period landing requires an open period");
        };
        let rows = bars.height();
        let append = proof.prepare_append(bars)?;
        let replaced_last_fine = append.replaces();
        let rows = rows.checked_add(usize::from(!replaced_last_fine))
            .ok_or_else(|| capacity_overflow(FORMING_ROLE))?;
        let mut publish_row;
        let checkpoint_landing = match landing {
            FoldLanding::Cumulator { reservation, .. } => {
                CheckpointLanding::Reserved(FoldAccount { reservation, resident, fixed: closed_bytes, rows }, None)
            }
            FoldLanding::Forming => {
                let reservation = &mut self.reservation;
                CheckpointLanding::Reserved(FoldAccount { reservation, resident, fixed: 0, rows }, None)
            }
            FoldLanding::Batch(publish) => {
                let reservation = &mut self.reservation;
                publish_row = |row: &DataFrame, budget: &mut MemoryBudget| publish(row, true, budget);
                CheckpointLanding::Reserved(
                    FoldAccount { reservation, resident, fixed: 0, rows }, Some(&mut publish_row),
                )
            }
            FoldLanding::Draft => CheckpointLanding::Draft,
        };
        let keeps_charges = checkpoint_landing.retains_enclosing_plan();
        let row = aggregate.as_mut().expect("checkpoint was initialized").publish_bar_checked(
            append, &timed, last_ts, &mut scope, checkpoint_landing, check_i64,
        )?;
        drop(admitted);
        drop(single);
        if keeps_charges {
            scope.commit();
        }
        Ok(FoldOutcome::Updated { row, replaced_last_fine })
    }
}
