use std::borrow::Cow;

use volas_core::{
    grow_vec_with_base, reserve_row_storage, BufferKind, Column, DType, DataFrame,
    Lifetime, LosslessCast, MaterializationPlan, MemoryBudget, PlanSlot, Result, SharingMode,
    SliceMode, Tz, VolasError,
};

use crate::fold_input::{single_row_slice, FoldLayout};
use crate::fold_plan::ROLE;
use crate::time_frame::period_key;

use super::aggregate::{period_order_error, FORMING_ROLE};
use super::{
    check_row_i64, check_tz_awareness, defer_non_memory, last_timestamp, materialize_new_period,
    validate_open_bars_input, FoldOutcome, FormingBar, FormingState, RunningAggregate, TimedBar,
};

enum BatchFoldError<E> {
    Fold(VolasError),
    Publish(E),
}

impl<E> From<VolasError> for BatchFoldError<E> {
    fn from(error: VolasError) -> Self {
        Self::Fold(error)
    }
}

enum FollowColumn<'a> {
    Missing(DType, PlanSlot),
    KeepRaw {
        bars: &'a Column,
        before: &'a Column,
        cell: &'a Column,
        is_count: bool,
    },
    Retain {
        casts: Option<(LosslessCast<'a>, LosslessCast<'a>)>,
        cell: &'a Column,
    },
}

impl FormingBar {
    /// Bring the open period in line with an in-place cell or column write: `before`
    /// and `after` are the 1-row data-column slices of the forming row before and after
    /// the write (`None` when the frame has no rows); `empty_next` is the 0-row data
    /// schema when the frame is empty after a schema write.
    ///
    /// Atomic: on any error, `self` is unchanged.
    #[doc(hidden)]
    pub fn follow(
        &mut self,
        before: Option<&DataFrame>,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        match self.follow_state(before, after, empty_next, budget)? {
            Some(state) => self.commit_state(state, budget),
            None => {
                let rows = self.state.rows();
                let retained = self.retained_bytes();
                self.reserve_state(budget, rows, retained, retained)
            }
        }
    }

    pub(super) fn follow_state(
        &self,
        before: Option<&DataFrame>,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<Option<FormingState>> {
        let next_empty_seed = match empty_next {
            Some(frame) if frame.height() == 0 => Some(self.empty_seed_for(frame)?),
            _ => None,
        };
        let (Some(before), Some(after)) = (before, after) else {
            let next_state = if let Some(seed) = next_empty_seed {
                Some(FormingState::EmptySeed(seed))
            } else if !matches!(self.state, FormingState::EmptySeed(_)) {
                Some(FormingState::Unseeded)
            } else {
                None
            };
            return Ok(next_state);
        };
        let FormingState::Open {
            bars: held,
            key: open_key,
            ..
        } = &self.state
        else {
            let tz = validate_open_bars_input(after, &self.spec)?;
            let key = period_key(after, self.time_frame, &tz)?;
            let cloned = budget.transient(|scope| super::aggregate::clone_frame_for_fold(after, scope))?;
            return Ok(Some(FormingState::Open {
                bars: cloned,
                key,
                aggregate: None,
                layout: None,
            }));
        };
        let open_key = *open_key;
        let n = held.height();
        let mut mat = MaterializationPlan::new("open period bytes", n);
        let output = mat.push(
            BufferKind::RawWords {
                count: after.width(),
                elem_bytes: std::mem::size_of::<Column>(),
            },
            SharingMode::Owned,
            Lifetime::Persistent,
        );
        let mut changes: Vec<FollowColumn<'_>> = Vec::new();
        let changes_bytes =
            (after.width() as u128).saturating_mul(std::mem::size_of::<FollowColumn<'_>>() as u128);
        let changes_slot = if after.width() > 0 {
            budget.check_transient(after.width(), changes_bytes, "open period column plans")?;
            reserve_row_storage(after.width(), "open period column plans", |n| {
                changes.try_reserve_exact(n)
            })?;
            Some(mat.push(
                BufferKind::Overhead {
                    bytes: changes_bytes,
                },
                SharingMode::Owned,
                Lifetime::Transient { stage: 1 },
            ))
        } else {
            None
        };
        for (name, cell) in after.names().iter().zip(after.columns()) {
            let dtype = cell.dtype();
            let op = self.spec.op_for(name);
            if !op.supports(dtype) {
                return Err(VolasError::DType(format!(
                    "aggregation spec: cannot {} the {dtype} column {name:?}",
                    op.name()
                )));
            }
            let expected = op.result_dtype(dtype);
            if expected != dtype {
                return Err(VolasError::DType(format!(
                    "aggregation spec: {} column {name:?} requires {expected}, got {dtype}",
                    op.name()
                )));
            }
            let action = match held.column(name) {
                Ok(bars)
                    if op.supports(bars.dtype())
                        && op.result_dtype(bars.dtype()) == dtype
                        && (bars.dtype() != dtype || op == volas_core::CombineOp::Count) =>
                {
                    FollowColumn::KeepRaw {
                        bars,
                        before: before.column(name)?,
                        cell,
                        is_count: op == volas_core::CombineOp::Count,
                    }
                }
                Ok(bars) => {
                    let planned = bars.plan_lossless_cast(dtype, &mut mat, Lifetime::Persistent, 0);
                    let casts = if let Some(bars) = defer_non_memory(planned)? {
                        let was = before.column(name)?;
                        let before_cast = was.plan_lossless_cast(
                            dtype,
                            &mut mat,
                            Lifetime::Transient { stage: 1 },
                            1,
                        )?;
                        Some((bars, before_cast))
                    } else {
                        None
                    };
                    FollowColumn::Retain { casts, cell }
                }
                Err(_) => FollowColumn::Missing(
                    dtype,
                    mat.push(
                        Column::na_buffer_kind(dtype, n),
                        SharingMode::Owned,
                        Lifetime::Persistent,
                    ),
                ),
            };
            changes.push(action);
        }
        let bars = budget.transient(|scope| {
            let mut admitted = mat.admit(scope)?;
            if let Some(slot) = changes_slot {
                admitted.claim_external(slot, changes_bytes);
            }
            let mut columns = admitted.alloc_vec(output, changes.len())?;
            for (name, action) in after.names().iter().zip(changes) {
                let next = match action {
                    FollowColumn::Missing(dtype, slot) => {
                        Column::na_of_admitted(dtype, n, &mut admitted, slot)?
                    }
                    FollowColumn::KeepRaw {
                        bars,
                        before,
                        cell,
                        is_count,
                    } => {
                        if before.equals_exact(cell) {
                            bars.clone()
                        } else if n == 1 && !is_count {
                            cell.clone()
                        } else {
                            return Err(forming_row_overwrite_error(name, n));
                        }
                    }
                    FollowColumn::Retain { casts, cell } => {
                        let kept = if let Some((bars, before_cast)) = casts {
                            if let Some(bars) = defer_non_memory(bars.execute(&mut admitted))? {
                                defer_non_memory(before_cast.execute(&mut admitted))?
                                    .filter(|was| was.equals_exact(cell))
                                    .map(|_| bars)
                            } else {
                                before_cast.discard(&mut admitted);
                                None
                            }
                        } else {
                            None
                        };
                        match kept {
                            Some(bars) => bars,
                            None if n == 1 => cell.clone(),
                            None => {
                                return Err(forming_row_overwrite_error(name, n));
                            }
                        }
                    }
                };
                columns.push(next);
            }
            admitted.finish();
            let names = after.names().to_vec();
            DataFrame::new(names, columns, Some((**held.index()).clone()))
        })?;
        Ok(Some(FormingState::Open {
            bars,
            key: open_key,
            aggregate: None,
            layout: None,
        }))
    }

    fn stage_batch(
        &self,
        fine: &DataFrame,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
        check_i64: impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(FormingState, DataFrame, bool)> {
        budget.transient(|scope| {
            let (fine_ts, fine_tz) = self.validate_fine_batch(fine, target_tz, scope)?;
            self.check_batch_order(fine_ts)?;
            if !self.reservation.is_tracked_by(scope) {
                scope.charge_persistent(self.state.rows(), self.retained_bytes(), FORMING_ROLE)?;
            }
            let mut staged = self.stage_shared_state(scope)?;
            let (rows, replaces) = staged.fold_batch_in_place(
                fine, fine_ts, fine_tz, target_tz, target_index_name, scope, check_i64,
            )?;
            Ok((staged.state, rows, replaces))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_batch_in_place(
        &mut self,
        fine: &DataFrame,
        fine_ts: &[i64],
        fine_tz: &Tz,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
        mut check_i64: impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(DataFrame, bool)> {
        let had_open = self.bars().is_some();
        let mut replaces_forming = false;
        let mut scope = budget.scope();
        let mut out_rows: Vec<DataFrame> = Vec::new();
        let mut start = 0;
        while start < fine.height() {
            let grid_tz = self.grid_tz(target_tz);
            let run_end = self.same_period_run_end(fine_ts, start, &grid_tz);
            if run_end - start > 1 {
                let (row, updated_open) = self.fold_same_period_run(
                    fine,
                    fine_ts,
                    fine_tz,
                    start,
                    run_end,
                    target_tz,
                    target_index_name,
                    &mut scope,
                    &mut check_i64,
                )?;
                if start == 0 && had_open && updated_open {
                    replaces_forming = true;
                }
                push_out_row(&mut out_rows, row, fine.height(), &scope)?;
            } else {
                match self.fold_staged(
                    fine,
                    start,
                    (target_tz, target_index_name),
                    &mut scope,
                    &mut check_i64,
                )? {
                    FoldOutcome::Updated { row, .. } => {
                        if start == 0 && had_open {
                            replaces_forming = true;
                        }
                        if let Some(last) = out_rows.last_mut() {
                            *last = row;
                        } else {
                            push_out_row(&mut out_rows, row, fine.height(), &scope)?;
                        }
                    }
                    FoldOutcome::RolledOver { new_row, .. } => {
                        push_out_row(&mut out_rows, new_row, fine.height(), &scope)?;
                    }
                }
            }
            start = run_end;
        }
        let mut rows = out_rows.into_iter();
        let mut combined = rows
            .next()
            .expect("non-empty batch produces at least one row");
        for row in rows {
            combined.append_new_with_budget(&row, &mut scope)?;
        }
        scope.commit();
        Ok((combined, replaces_forming))
    }

    fn check_batch_order(&self, fine_ts: &[i64]) -> Result<()> {
        if let (Some(&first), Some(prev)) = (fine_ts.first(), self.last_ts()) {
            if first < prev {
                return Err(VolasError::Value(
                    "cannot append an out-of-order bar to a period-aggregated DataFrame \
                     (its timestamp precedes the forming period's latest bar); handle late / \
                     re-ordered feed data before folding so the OHLCV stays monotonic"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    fn grid_tz(&self, target_tz: &Tz) -> Tz {
        match &self.state {
            FormingState::Open { bars, .. } => bars.index().tz(),
            FormingState::EmptySeed(seed) => seed.index().tz(),
            FormingState::Unseeded => target_tz.clone(),
        }
    }

    fn same_period_run_end(&self, fine_ts: &[i64], start: usize, grid_tz: &Tz) -> usize {
        let mut cursor = self.time_frame.period_cursor(grid_tz);
        let Ok(run_key) = cursor.period_start(fine_ts[start]) else {
            return start + 1;
        };
        let mut end = start + 1;
        while end < fine_ts.len() {
            let next_ts = fine_ts[end];
            if next_ts < fine_ts[end - 1] {
                break;
            }
            let Ok(next_key) = cursor.period_start(next_ts) else {
                break;
            };
            if next_key != run_key {
                break;
            }
            end += 1;
        }
        end
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_same_period_run(
        &mut self,
        fine: &DataFrame,
        fine_ts: &[i64],
        fine_tz: &Tz,
        start: usize,
        end: usize,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(DataFrame, bool)> {
        let mut scope = budget.scope();
        let run_slice = if start == 0 && end == fine.height() {
            Cow::Borrowed(fine)
        } else {
            Cow::Owned(fine.slice_rows_in_budget(start, end, SliceMode::ReadOnly, &mut scope)?)
        };
        let run_ts = &fine_ts[start..end];

        let (grid_tz, grid_name, open_key, prev_last_ts) = match &self.state {
            FormingState::Open { bars, key, .. } => (
                bars.index().tz(),
                bars.index().name().map(str::to_owned),
                Some(*key),
                Some(last_timestamp(bars)?),
            ),
            FormingState::EmptySeed(seed) => (
                seed.index().tz(),
                seed.index()
                    .name()
                    .or(target_index_name)
                    .map(str::to_owned),
                None,
                None,
            ),
            FormingState::Unseeded => (
                target_tz.clone(),
                target_index_name
                    .or_else(|| fine.index().name())
                    .map(str::to_owned),
                None,
                None,
            ),
        };
        check_tz_awareness(fine_tz, &grid_tz)?;
        let run_key = self.time_frame.period_start(run_ts[0], &grid_tz)?;

        if open_key == Some(run_key) {
            let FormingState::Open { bars, .. } = &mut self.state else {
                unreachable!("open_key is Some only in Open state");
            };
            let admitted = bars.admit_data_rows_in_budget(&run_slice, &mut scope)?;
            scope.mark_transient();
            for r in 0..admitted.height() {
                let mut row_scope = scope.scope();
                let single = single_row_slice(&admitted, r, &mut row_scope)?;
                row_scope.mark_transient();
                let plan = bars.index().admit_input(single.index())?.row_plan(0, 0)?;
                let prepared = bars.prepare_row_append(&single, true, &plan, &mut row_scope)?;
                bars.commit_prepared_rows(&single, true, plan, prepared);
                drop(single);
                row_scope.commit();
            }
            drop(admitted);
            drop(run_slice);
            let agg = RunningAggregate::new_in_budget(
                bars,
                &self.spec,
                self.time_frame,
                &grid_tz,
                &mut scope,
            )?;
            let row = super::aggregate::clone_frame_for_fold(agg.current(), &mut scope)?;
            check_row_i64(&row, check_i64)?;
            if let FormingState::Open {
                aggregate, layout, ..
            } = &mut self.state
            {
                *aggregate = Some(agg);
                *layout = None;
            }
            scope.commit();
            return Ok((row, true));
        }

        if let (Some(open_key), Some(prev_last_ts)) = (open_key, prev_last_ts) {
            if run_key <= open_key || run_ts[0] <= prev_last_ts {
                return Err(period_order_error());
            }
        }

        let admitted: Cow<'_, DataFrame> = match &self.state {
            FormingState::Open { bars, .. } => {
                bars.admit_data_rows_in_budget(&run_slice, &mut scope)?
            }
            FormingState::EmptySeed(seed) => {
                seed.admit_data_rows_in_budget(&run_slice, &mut scope)?
            }
            FormingState::Unseeded => {
                validate_open_bars_input(&run_slice, &self.spec)?;
                Cow::Borrowed(run_slice.as_ref())
            }
        };
        scope.mark_transient();
        let strictly_increasing = run_ts.windows(2).all(|w| w[1] > w[0]);
        let mut next_open = {
            let init_len = if strictly_increasing {
                admitted.height()
            } else {
                1
            };
            let mut mat = MaterializationPlan::new(ROLE, init_len);
            let open_plan = admitted.plan_owned_slice(0, init_len, &mut mat);
            let mut mat_admitted = mat.admit(&mut scope)?;
            let df = open_plan.execute(&mut mat_admitted, grid_name, grid_tz.clone())?;
            mat_admitted.finish();
            df
        };
        if !strictly_increasing {
            for r in 1..admitted.height() {
                let mut row_scope = scope.scope();
                let single = single_row_slice(&admitted, r, &mut row_scope)?;
                row_scope.mark_transient();
                let plan = next_open
                    .index()
                    .admit_input(single.index())?
                    .row_plan(0, 0)?;
                let prepared =
                    next_open.prepare_row_append(&single, true, &plan, &mut row_scope)?;
                next_open.commit_prepared_rows(&single, true, plan, prepared);
                drop(single);
                row_scope.commit();
            }
        }
        drop(admitted);
        drop(run_slice);
        let agg = RunningAggregate::new_in_budget(
            &next_open,
            &self.spec,
            self.time_frame,
            &grid_tz,
            &mut scope,
        )?;
        let row = super::aggregate::clone_frame_for_fold(agg.current(), &mut scope)?;
        check_row_i64(&row, check_i64)?;
        self.state = FormingState::Open {
            bars: next_open,
            key: run_key,
            aggregate: Some(agg),
            layout: None,
        };
        scope.commit();
        Ok((row, false))
    }

    /// Fold a fine batch atomically and hand its coarse rows to `publish`.
    /// The first row replaces the target's forming row when the batch extends
    /// the existing period. Empty batches validate the schema without publishing.
    ///
    /// Only genuinely transient coarse batch rows (and rolled-over intermediate
    /// periods) are released by lifetime when `publish` finishes; this forming
    /// bar's retained state and `publish`'s own persistent charges stay committed
    /// on `budget`. On any error, `self` and `budget` are unchanged.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn fold_batch_into<T, E>(
        &mut self,
        target: &mut T,
        fine: &DataFrame,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
        mut check_i64: impl FnMut(&T, &str, i64) -> Result<()>,
        publish: impl FnOnce(&mut T, &DataFrame, bool, &mut MemoryBudget) -> std::result::Result<(), E>,
        mut map_err: impl FnMut(VolasError) -> E,
    ) -> std::result::Result<(), E> {
        if fine.height() == 0 {
            return budget.transient(|scope| {
                self.validate_fine_batch(fine, target_tz, scope).map(drop)
            }).map_err(&mut map_err);
        }
        if fine.height() == 1 {
            budget.transient(|scope| {
                let (timestamps, _) = self.validate_fine_batch(fine, target_tz, scope)?;
                self.check_batch_order(timestamps)
            }).map_err(&mut map_err)?;
            // The prepared append lends the raw buffers until the publisher succeeds.
            // Landing afterward preserves unique buffers and makes callback refusal atomic.
            let target = std::cell::RefCell::new(target);
            let mut publish = Some(publish);
            return self.fold_single_into(
                fine, (target_tz, target_index_name), budget,
                &mut |name, value| check_i64(&**target.borrow(), name, value),
                &mut |rows, replaces, budget| {
                    publish.take().expect("one batch publication")(
                        &mut **target.borrow_mut(), rows, replaces, budget,
                    ).map_err(BatchFoldError::Publish)
                },
            ).map_err(|error| match error {
                BatchFoldError::Fold(error) => map_err(error),
                BatchFoldError::Publish(error) => error,
            });
        }
        let (state, rows, replaces) = self.stage_batch(
            fine, target_tz, target_index_name, budget,
            |name, value| check_i64(target, name, value),
        ).map_err(&mut map_err)?;
        let retained = state.retained_bytes();
        let peak = self.state.coexisting_bytes(&state, Some(&rows));
        let count = state.rows();
        let mut scope = budget.scope();
        let stage = self.reservation.stage_growth(&mut scope, count, peak, FORMING_ROLE)
            .map_err(&mut map_err)?;
        let settlement = self.reservation.preflight_stage(stage, retained, count, FORMING_ROLE)
            .map_err(&mut map_err)?;
        publish(target, &rows, replaces, &mut scope)?;
        drop(rows);
        settlement.publish();
        self.state = state;
        scope.commit();
        Ok(())
    }

    pub(super) fn stage_first_bar_inner(
        &self,
        single: &DataFrame,
        grid: Option<(&Tz, Option<&str>)>,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(FormingState, DataFrame)> {
        let (schema_ref, tz, index_name) = match &self.state {
            FormingState::EmptySeed(seed) => (
                seed,
                seed.index().tz(),
                seed.index().name().or_else(|| grid.and_then(|(_, n)| n)),
            ),
            FormingState::Unseeded => {
                let bar_tz = validate_open_bars_input(single, &self.spec)?;
                let (tz, name) = match grid {
                    Some((target_tz, target_name)) => {
                        (target_tz.clone(), target_name.or_else(|| single.index().name()))
                    }
                    None => (bar_tz, single.index().name()),
                };
                (single, tz, name)
            }
            FormingState::Open { .. } => unreachable!("stage_first_bar requires no open period"),
        };
        let mut scope = budget.scope();
        let mut layout = None;
        let admitted = FoldLayout::admit_cached(
            &mut layout,
            schema_ref,
            single,
            |n| self.spec.op_for(n),
            self.spec.reduction_options(),
            &mut scope,
        )?;
        scope.mark_transient();
        let proof = admitted.bar()?;
        let timed = TimedBar::new(&proof, self.time_frame, &tz)?;
        let (next_open, new_row, next_agg) =
            materialize_new_period(&proof, &timed, index_name, &mut scope)?;
        super::check_row_i64(&new_row, check_i64)?;
        let key = timed.key();
        drop(admitted);
        let next_state = FormingState::Open {
            bars: next_open,
            key,
            aggregate: Some(next_agg),
            layout,
        };
        scope.commit();
        Ok((next_state, new_row))
    }

    pub(super) fn empty_seed_for(&self, frame: &DataFrame) -> Result<DataFrame> {
        let held = self.raw_bars_or_seed();
        let mut names = Vec::new();
        let mut columns = Vec::new();
        for (name, display) in frame.names().iter().zip(frame.columns()) {
            let op = self.spec.op_for(name);
            let dtype = held
                .and_then(|h| h.column(name).ok())
                .map(Column::dtype)
                .filter(|&dtype| op.supports(dtype) && op.result_dtype(dtype) == display.dtype())
                .unwrap_or(display.dtype());
            if !op.supports(dtype) {
                return Err(VolasError::DType(format!(
                    "aggregation spec: cannot {} the {dtype} column {name:?}",
                    op.name()
                )));
            }
            let expected = self.spec.result_dtype(name, dtype);
            if expected != display.dtype() {
                return Err(VolasError::DType(format!(
                    "aggregation spec: {} column {name:?} requires {expected}, got {}",
                    op.name(),
                    display.dtype(),
                )));
            }
            let column = if dtype == display.dtype() {
                display.clone()
            } else {
                Column::na_of(dtype, 0)?
            };
            names.push(name.clone());
            columns.push(column);
        }
        DataFrame::new(names, columns, Some((**frame.index()).clone()))
    }

    pub(crate) fn current_row(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::Open { aggregate, .. } => aggregate.as_ref().map(RunningAggregate::current),
            _ => None,
        }
    }
}

fn push_out_row(
    out_rows: &mut Vec<DataFrame>,
    row: DataFrame,
    max_rows: usize,
    budget: &MemoryBudget,
) -> Result<()> {
    if out_rows.len() == out_rows.capacity() {
        grow_vec_with_base(budget, 0, out_rows, max_rows, "folded period rows")?;
    }
    out_rows.push(row);
    Ok(())
}

fn forming_row_overwrite_error(name: &str, n: usize) -> VolasError {
    VolasError::Value(format!(
        "cannot overwrite column {name:?} of the forming row: it is the cumulation \
         of the {n} fine bars folded into the open period, so no single value \
         replaces it exactly. Write to closed rows, or re-send the latest fine bar \
         with corrected values."
    ))
}
