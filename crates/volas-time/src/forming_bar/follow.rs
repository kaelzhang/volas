use std::borrow::Cow;

use volas_core::{
    BufferKind, Column, DType, DataFrame,
    Lifetime, LosslessCast, MaterializationPlan, MemoryBudget, PlanSlot, Result, SharingMode,
    SliceMode, Tz, VolasError,
};

use crate::agg::check_display_dtype;
use crate::fold_input::{single_row_slice, FoldLayout, RowLanding};
use crate::fold_plan::ROLE;
use crate::time_frame::period_key;

use super::aggregate::{period_order_error, FORMING_ROLE};
use super::{
    check_tz_awareness, defer_non_memory, last_timestamp, materialize_new_period,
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
        let mut scope = budget.scope();
        let old = self.state.allocation_bytes(None, None, &mut scope)?;
        let imported = old.saturating_sub(self.reservation.covered_bytes(&scope));
        scope.charge_persistent(self.state.rows(), imported, FORMING_ROLE)?;
        match self.follow_state(before, after, empty_next, &mut scope)? {
            Some(state) => self.publish_state_checked(state, None, scope, |_| Ok(())),
            None => {
                let rows = self.state.rows();
                self.reservation.publish_from_scope(scope, rows, old, old, FORMING_ROLE, |_| Ok(()))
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
            let mut scope = budget.scope();
            let cloned = super::clone_frame(after, &mut scope, "frame columns")?;
            scope.commit();
            return Ok(Some(FormingState::Open {
                bars: cloned,
                key,
                aggregate: None,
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
        let (mut changes, directory) = crate::fold_plan::reserve_fold_directory::<FollowColumn<'_>>(
            budget, after.width(), "open period column plans",
        )?;
        for (name, cell) in after.names().iter().zip(after.columns()) {
            let dtype = cell.dtype();
            let op = self.spec.op_for(name);
            check_display_dtype(op, name, dtype, dtype)?;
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
        let mut scope = budget.scope();
        let bars = (|scope: &mut volas_core::BudgetScope<'_>| {
            let mut admitted = mat.admit(scope)?;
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
        })(&mut scope)?;
        drop(directory);
        scope.commit();
        Ok(Some(FormingState::Open {
            bars,
            key: open_key,
            aggregate: None,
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
        let mut staged_scope = budget.scope();
        let (state, rows, replaces) = (|scope: &mut volas_core::BudgetScope<'_>| {
            let (fine_ts, fine_tz) = self.validate_fine_batch(fine, target_tz, scope)?;
            self.check_batch_order(fine_ts)?;
            let covered = self.reservation.covered_bytes(scope);
            let mut staged = self.stage_shared_state(scope)?;
            let (rows, replaces) = staged.fold_batch_in_place(
                fine, fine_ts, fine_tz, target_tz, target_index_name, &self.state,
                covered, scope, check_i64,
            )?;
            Ok::<_, VolasError>((staged.state, rows, replaces))
        })(&mut staged_scope)?;
        let covered = self.reservation.covered_bytes(&staged_scope);
        let resident = self.state.allocation_bytes(Some(&state), Some(&rows), &mut staged_scope)?;
        let directories = state.column_directory_bytes() + rows.column_directory_bytes();
        staged_scope.commit_net(state.rows(), resident.saturating_sub(covered) + directories, FORMING_ROLE)?;
        Ok((state, rows, replaces))
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_batch_in_place(
        &mut self,
        fine: &DataFrame,
        fine_ts: &[i64],
        fine_tz: &Tz,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        original: &FormingState,
        covered: u128,
        budget: &mut MemoryBudget,
        mut check_i64: impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(DataFrame, bool)> {
        let mut combined: Option<DataFrame> = None;
        let mut replaces_forming = false;
        let mut staged_credit = volas_core::MemoryReservation::default();
        let mut start = 0;
        while start < fine.height() {
            let grid_tz = self.grid_tz(target_tz);
            let run_end = self.same_period_run_end(fine_ts, start, &grid_tz);
            let mut scope = budget.scope();
            let already_paid = covered + staged_credit.covered_bytes(&scope);
            let resident = original.allocation_bytes(Some(&self.state), &combined, &mut scope)?;
            scope.charge_persistent(
                self.state.rows(), resident.saturating_sub(already_paid), FORMING_ROLE,
            )?;
            let (row, updated_open) = if run_end - start > 1 {
                self.fold_same_period_run(
                    fine, fine_ts, fine_tz, start, run_end, target_tz,
                    target_index_name, &mut scope, &mut check_i64,
                )?
            } else {
                match self.fold_staged(
                    fine, start, (target_tz, target_index_name), &mut scope, &mut check_i64,
                )? {
                    FoldOutcome::Updated { row, .. } => (row, true),
                    FoldOutcome::RolledOver { new_row, .. } => (new_row, false),
                }
            };
            if let Some(output) = &mut combined {
                let resident = original.allocation_bytes(
                    Some(&self.state), [&*output, &row], &mut scope,
                )?;
                let in_plan = scope.added_bytes();
                scope.charge_persistent(
                    output.height(), resident.saturating_sub(already_paid + in_plan), FORMING_ROLE,
                )?;
                output.append_in_window(&row, 0, 0, &mut scope)?;
                drop(row);
            } else {
                replaces_forming = original.rows() != 0 && updated_open;
                combined = Some(row);
            }
            let next = original.allocation_bytes(Some(&self.state), &combined, &mut scope)?;
            let directories = self.state.column_directory_bytes()
                + combined.as_ref().map_or(0, DataFrame::column_directory_bytes);
            let next = next.saturating_sub(covered) + directories;
            staged_credit.publish_from_scope(
                scope, self.state.rows(), next, next, FORMING_ROLE, |_| Ok::<_, VolasError>(()),
            )?;
            start = run_end;
        }
        staged_credit.return_to_plan();
        Ok((combined.expect("non-empty batch produces at least one row"), replaces_forming))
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
        let layout = match &self.state {
            FormingState::Open { aggregate: Some(aggregate), .. } => Some(aggregate.layout().clone()),
            _ => None,
        };

        if open_key == Some(run_key) {
            let FormingState::Open { bars, .. } = &mut self.state else {
                unreachable!("open_key is Some only in Open state");
            };
            let admitted = bars.admit_data_rows_in_budget(&run_slice, &mut scope)?;
            scope.mark_transient();
            land_raw_run(bars, &admitted, 0, &mut scope)?;
            drop(admitted);
            drop(run_slice);
            let agg = RunningAggregate::new_in_budget(
                bars,
                &self.spec,
                self.time_frame,
                &grid_tz,
                layout.as_ref(),
                Some(check_i64),
                &mut scope,
            )?;
            let row = super::clone_frame(agg.current(), &mut scope, "frame columns")?;
            if let FormingState::Open {
                aggregate, ..
            } = &mut self.state
            {
                *aggregate = Some(agg);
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
            land_raw_run(&mut next_open, &admitted, 1, &mut scope)?;
        }
        drop(admitted);
        drop(run_slice);
        let agg = RunningAggregate::new_in_budget(
            &next_open,
            &self.spec,
            self.time_frame,
            &grid_tz,
            layout.as_ref(),
            Some(check_i64),
            &mut scope,
        )?;
        let row = super::clone_frame(agg.current(), &mut scope, "frame columns")?;
        self.state = FormingState::Open {
            bars: next_open,
            key: run_key,
            aggregate: Some(agg),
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
        let mut scope = budget.scope();
        let (state, rows, replaces) = self.stage_batch(
            fine, target_tz, target_index_name, &mut scope,
            |name, value| check_i64(target, name, value),
        ).map_err(&mut map_err)?;
        self.publish_state_checked(state, Some(&rows), scope, |scope| {
            publish(target, &rows, replaces, scope).map_err(BatchFoldError::Publish)
        }).map_err(|error| match error {
            BatchFoldError::Fold(error) => map_err(error),
            BatchFoldError::Publish(error) => error,
        })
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
            check_display_dtype(op, name, dtype, display.dtype())?;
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

fn land_raw_run(
    bars: &mut DataFrame,
    incoming: &DataFrame,
    start: usize,
    budget: &mut MemoryBudget,
) -> Result<()> {
    if start == 0 && incoming.index().is_strict_datetime() {
        RowLanding::for_raw(bars, incoming)?.prepare(budget)?.land();
        return Ok(());
    }
    for row in start..incoming.height() {
        let mut scope = budget.scope();
        let single = single_row_slice(incoming, row, &mut scope)?;
        scope.mark_transient();
        RowLanding::for_raw(bars, &single)?.prepare(&mut scope)?.land();
        drop(single);
        scope.commit();
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{Index, IndexKind};
    use crate::{Agg, AggSpec, TimeFrame};

    #[test]
    fn refusing_the_follow_plan_directory_preserves_the_original_open_period() {
        let width = 7;
        let index = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
        let before = DataFrame::new(
            (0..width).map(|i| format!("column{i}")).collect(),
            (0..width).map(|i| Column::i64(vec![i as i64])).collect(),
            Some(index),
        ).unwrap();
        let mut budget = MemoryBudget::host_default();
        let mut forming = FormingBar::from_bars(
            before.try_clone().unwrap(), TimeFrame::Min5, AggSpec::new(Agg::Last, []), &mut budget,
        ).unwrap();
        let committed = budget.committed();
        let identity = forming.bars().unwrap().columns()[0].storage_identity();
        let (result, fired) = crate::agg::allocation::refuse_next_layout(
            width * std::mem::size_of::<FollowColumn<'_>>(),
            std::mem::align_of::<FollowColumn<'_>>(),
            || forming.follow(Some(&before), Some(&before), None, &mut budget),
        );
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(message)) if message.contains("open period column plans")));
        assert_eq!(budget.committed(), committed);
        assert_eq!(forming.last_ts(), Some(0));
        assert!(forming.bars().unwrap().equals(&before));
        assert_eq!(forming.bars().unwrap().columns()[0].storage_identity(), identity);
    }
}
