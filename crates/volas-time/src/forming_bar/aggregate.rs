use volas_core::index::RowPlan;
use volas_core::materialization::{capacity_overflow, MemoryReservation};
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
        self.current.allocated_bytes() + self.state_bytes(None)
    }

    pub(super) fn ops_bytes(&self) -> u128 {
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
            current: clone_frame_for_fold(&self.current, budget)?,
            ops,
            checkpoint: self.checkpoint.clone(),
            tf: self.tf,
            last_ts: self.last_ts,
        })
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
        self.publish_bar_checked(
            append, timed, previous, budget, None, (&mut |_, _| Ok(()), None::<RowPublisher<'_, VolasError>>),
        )?;
        Ok(())
    }

    fn publish_bar_checked<E: From<VolasError>>(
        &mut self,
        append: AdmittedAppend<'_, '_>,
        timed: &TimedBar<'_, '_, '_, '_>,
        previous: i64,
        budget: &mut MemoryBudget,
        account: Option<FoldAccount<'_>>,
        (check_i64, publish): (&mut impl FnMut(&str, i64) -> Result<()>, Option<RowPublisher<'_, E>>),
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
        let publishes = publish.is_some();
        let mut account = account;
        if let Some(account) = &mut account {
            account.fixed += self.ops.capacity() as u128 * size_of::<(usize, usize, CombineOp)>() as u128;
        }
        let landing = append.into_landing()?;
        let raw_peak = landing.peak_bytes();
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
                let prepared = landing.prepare(budget)?;
                let bytes = prepared.retained_bytes();
                Ok((prepared, bytes))
            },
            account,
            check_i64,
            publish,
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
        )?
        .into_frame();
    let new_row = current.try_clone()?;
    let next_agg = RunningAggregate::from_current(current, timed, &mut scope)?;
    admitted.finish();
    scope.commit();
    Ok((next_open, new_row, next_agg))
}

/// Price and prepare a raw or closed row landing before publishing it.
pub(crate) struct RowLanding<'f, 'r> {
    frame: &'f mut DataFrame,
    rows: &'r DataFrame,
    plan: RowPlan<'r>,
    peak: u128,
    retained: u128,
}

impl<'f, 'r> RowLanding<'f, 'r> {
    pub(crate) fn new(
        frame: &'f mut DataFrame,
        rows: &'r DataFrame,
        plan: RowPlan<'r>,
    ) -> Result<Self> {
        let layout = frame.row_growth_layout(rows, plan.replaces())?;
        let peak = layout.peak_bytes.saturating_sub(frame.allocated_bytes());
        Ok(Self { frame, rows, plan, peak, retained: layout.retained_bytes })
    }

    pub(crate) fn peak_bytes(&self) -> u128 {
        self.peak
    }

    pub(crate) fn prepare(self, budget: &mut MemoryBudget) -> Result<PreparedLanding<'f, 'r>> {
        let count = self.frame.height().saturating_add(self.plan.appended());
        budget.check_transient(count, self.peak, ROLE)?;
        let mut scope = budget.scope();
        let mut prepared = self.frame.prepare_row_append(self.rows, true, &self.plan, &mut scope)?;
        prepared.retain_prepared_charge();
        let used = scope.added_bytes();
        scope.charge_persistent(count, self.peak.saturating_sub(used), ROLE)?;
        scope.commit();
        Ok(PreparedLanding { landing: self, prepared })
    }
}

pub(crate) struct PreparedLanding<'f, 'r> {
    landing: RowLanding<'f, 'r>,
    prepared: volas_core::dataframe::PreparedRowAppend,
}

impl PreparedLanding<'_, '_> {
    pub(crate) fn retained_bytes(&self) -> u128 {
        self.landing.retained
    }

    pub(crate) fn land(self) {
        let RowLanding { frame, rows, plan, .. } = self.landing;
        frame.commit_prepared_rows(rows, true, plan, self.prepared);
    }
}

pub(super) fn clone_frame_for_fold(frame: &DataFrame, budget: &mut volas_core::BudgetScope<'_>) -> Result<DataFrame> {
    let width = frame.width();
    budget.charge_persistent(width, width as u128 * size_of::<volas_core::Column>() as u128, "frame columns")?;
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

type RowPublisher<'a, E> = &'a mut dyn FnMut(&DataFrame, &mut MemoryBudget) -> std::result::Result<(), E>;
type BatchPublisher<'a, E> = &'a mut dyn FnMut(&DataFrame, bool, &mut MemoryBudget) -> std::result::Result<(), E>;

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

    /// Attach prepared state before making it visible.
    pub(super) fn commit_state(
        &mut self,
        next_state: FormingState,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let rows = next_state.rows();
        let after = next_state.retained_bytes();
        self.reserve_state(budget, rows, after, self.state.coexisting_bytes(&next_state, None))?;
        self.state = next_state;
        Ok(())
    }

    pub(super) fn current_aggregate_bytes(&self) -> u128 {
        match &self.state {
            FormingState::Open { aggregate: Some(aggregate), .. } => aggregate.retained_bytes(),
            _ => 0,
        }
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
        if let FoldLanding::Batch(publish) = landing {
            let rows = next.rows();
            let peak = self.state.coexisting_bytes(&next, Some(row));
            let mut scope = budget.scope();
            let stage = self.reservation.stage_growth(&mut scope, rows, peak, FORMING_ROLE)?;
            let settlement = self.reservation.preflight_stage(stage, next.retained_bytes(), rows, FORMING_ROLE)?;
            publish(row, replaces, &mut scope)?;
            settlement.publish();
            self.state = next;
            scope.commit();
            Ok(())
        } else {
            self.commit_state(next, budget).map_err(E::from)
        }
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
        let resident = self.retained_bytes();
        let untracked_resident = match &landing {
            FoldLanding::Cumulator { reservation, closed } if !reservation.is_tracked_by(budget) => {
                resident + closed.as_ref().map_or(0, DataFrame::allocated_bytes)
            }
            FoldLanding::Forming | FoldLanding::Batch(_) if !self.reservation.is_tracked_by(budget) => resident,
            _ => 0,
        };
        let mut scope = budget.scope();
        if row >= bar.height() {
            self.validate_fine_bar(bar, &mut scope)?;
            volas_core::bounds::check_pos(row, bar.height(), "forming bar row")?;
        }
        let single = single_row_slice(bar, row, &mut scope)?;
        let FormingState::Open {
            bars, key: open_key, aggregate, layout: held_layout,
        } = &self.state else {
            scope.charge_persistent(1, untracked_resident, FORMING_ROLE)?;
            scope.mark_transient();
            let (next_state, new_row) =
                self.stage_first_bar_inner(&single, grid, &mut scope, check_i64)?;
            drop(single);
            if matches!(landing, FoldLanding::Draft) {
                scope.commit();
                self.state = next_state;
            } else {
                drop(scope);
                self.publish_fold_state(next_state, (&new_row, false), landing, budget)?;
            }
            return Ok(FoldOutcome::Updated { row: new_row, replaced_last_fine: false });
        };

        let open_key = *open_key;
        let tz = bars.index().tz();
        let last_ts = last_timestamp(bars)?;
        let mut layout = held_layout.clone();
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
                bars: next_open, key: timed.key(), aggregate: Some(next_agg), layout: None,
            };
            drop(admitted);
            drop(single);
            if let FoldLanding::Cumulator { reservation, closed } = landing {
                let previous = self.current_row().expect("cumulator fast path has a current row");
                let resident = resident + closed.as_ref().map_or(0, DataFrame::allocated_bytes);
                drop(scope);
                crate::cumulate::publish_cumulation(
                    closed, Some(std::borrow::Cow::Borrowed(previous)), next_state.retained_bytes(),
                    resident, reservation, budget,
                )?;
                self.state = next_state;
            } else if matches!(landing, FoldLanding::Draft) {
                scope.commit();
                self.state = next_state;
            } else {
                drop(scope);
                self.publish_fold_state(next_state, (&new_row, false), landing, budget)?;
            }
            return Ok(FoldOutcome::RolledOver { closed_key: open_key, new_row });
        }
        if timed.key() != open_key {
            return Err(period_order_error().into());
        }
        if aggregate.is_none() {
            scope.charge_persistent(bars.height(), untracked_resident, FORMING_ROLE)?;
            // A derived or restored period has no checkpoint yet. Seed from the
            // corrected raw bars so a resend does not reduce the displaced row.
            let mut corrected = clone_frame_for_fold(bars, &mut scope)?;
            let append = proof.prepare_append(&mut corrected)?;
            let replaced_last_fine = append.replaces();
            let (agg, out_row) = if replaced_last_fine {
                append.reserve(&mut scope)?.land();
                let agg = RunningAggregate::new_in_budget(
                    &corrected, &self.spec, self.time_frame, &tz, &mut scope,
                )?;
                let out = agg.current().try_clone()?;
                check_row_i64(&out, check_i64)?;
                (agg, out)
            } else {
                let mut agg = RunningAggregate::new_in_budget(
                    bars, &self.spec, self.time_frame, &tz, &mut scope,
                )?;
                let out = agg.publish_bar_checked(
                    append, &timed, last_ts, &mut scope, None, (check_i64, None::<RowPublisher<'_, E>>),
                )?;
                (agg, out)
            };
            let next_state = FormingState::Open {
                bars: corrected, key: open_key, aggregate: Some(agg), layout: None,
            };
            drop(admitted);
            drop(single);
            if matches!(landing, FoldLanding::Draft) {
                scope.commit();
                self.state = next_state;
            } else {
                drop(scope);
                self.publish_fold_state(next_state, (&out_row, true), landing, budget)?;
            }
            return Ok(FoldOutcome::Updated { row: out_row, replaced_last_fine });
        }

        let FormingState::Open { bars, aggregate, layout: held, .. } = &mut self.state else {
            unreachable!("same-period landing requires an open period");
        };
        let rows = bars.height();
        let append = proof.prepare_append(bars)?;
        let replaced_last_fine = append.replaces();
        let rows = rows.checked_add(usize::from(!replaced_last_fine))
            .ok_or_else(|| capacity_overflow(FORMING_ROLE))?;
        let keeps_charges = matches!(&landing, FoldLanding::Draft | FoldLanding::Batch(_));
        let mut publish_row;
        let (account, publish): (_, Option<RowPublisher<'_, E>>) = match landing {
            FoldLanding::Cumulator { reservation, closed } => {
                let closed_bytes = closed.as_ref().map_or(0, DataFrame::allocated_bytes);
                (Some(FoldAccount { reservation, resident: resident + closed_bytes, fixed: closed_bytes, rows }), None)
            }
            FoldLanding::Forming => {
                (Some(FoldAccount { reservation: &mut self.reservation, resident, fixed: 0, rows }), None)
            }
            FoldLanding::Batch(publish) => {
                publish_row = |row: &DataFrame, budget: &mut MemoryBudget| publish(row, true, budget);
                (Some(FoldAccount { reservation: &mut self.reservation, resident, fixed: 0, rows }), Some(&mut publish_row))
            }
            FoldLanding::Draft => (None, None),
        };
        let row = aggregate.as_mut().expect("checkpoint was initialized")
            .publish_bar_checked(append, &timed, last_ts, &mut scope, account, (check_i64, publish))?;
        drop(admitted);
        drop(single);
        *held = layout;
        if keeps_charges {
            scope.commit();
        }
        Ok(FoldOutcome::Updated { row, replaced_last_fine })
    }
}
