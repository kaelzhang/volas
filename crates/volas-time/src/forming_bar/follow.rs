use std::borrow::Cow;

use volas_core::materialization::MemoryReservation;
use volas_core::{
    grow_vec_with_base, reserve_row_storage, BufferKind, Column, DType, DataFrame,
    Lifetime, LosslessCast, MaterializationPlan, MemoryBudget, PlanSlot, Result, SharingMode,
    SliceMode, Tz, VolasError,
};

use crate::fold_input::{single_row_slice, FoldLayout};
use crate::fold_plan::ROLE;
use crate::time_frame::period_key;

use super::{
    check_row_i64, check_tz_awareness, defer_non_memory, last_timestamp, materialize_new_period,
    validate_open_bars_input, FoldOutcome, FormingBar, FormingState, RunningAggregate, TimedBar,
};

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
            match next_state {
                Some(state) => self.commit_state(state, budget)?,
                None => {
                    let rows = self.state.rows();
                    let after_bytes = self.retained_bytes();
                    self.with_atomic_reservation(
                        budget,
                        rows,
                        after_bytes,
                        "forming bar",
                        |_, _| Ok(()),
                    )?;
                }
            }
            return Ok(());
        };
        let FormingState::Open {
            bars: held,
            key: open_key,
            ..
        } = &self.state
        else {
            let tz = validate_open_bars_input(after, &self.spec)?;
            let key = period_key(after, self.time_frame, &tz)?;
            let cloned = after.try_clone()?;
            self.commit_state(
                FormingState::Open {
                    bars: cloned,
                    key,
                    aggregate: None,
                    layout: None,
                },
                budget,
            )?;
            return Ok(());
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
        self.commit_state(
            FormingState::Open {
                bars,
                key: open_key,
                aggregate: None,
                layout: None,
            },
            budget,
        )?;
        Ok(())
    }

    /// Fold all rows of `fine` into this forming bar atomically within `budget`,
    /// returning `(coarse_rows, replaces_forming)`.
    ///
    /// - When `replaces_forming` is `true`, `coarse_rows[0]` replaces the target
    ///   frame's current forming (last) row and `coarse_rows[1..]` are appended.
    /// - When `replaces_forming` is `false`, all `coarse_rows` are appended.
    /// - On any error, `self` is unchanged.
    #[doc(hidden)]
    pub fn fold_batch(
        &mut self,
        fine: &DataFrame,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
    ) -> Result<(DataFrame, bool)> {
        self.fold_batch_checked(fine, target_tz, target_index_name, budget, |_, _| Ok(()))
    }

    /// Like [`fold_batch`](Self::fold_batch), invoking `check_i64` for every
    /// `i64` column value in destination order on each intermediate bar before
    /// reducing later columns or bars.
    #[doc(hidden)]
    pub fn fold_batch_checked(
        &mut self,
        fine: &DataFrame,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
        mut check_i64: impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(DataFrame, bool)> {
        if fine.height() == 0 {
            return budget.transient(|scope| {
                self.fold_batch_in_place(fine, target_tz, target_index_name, scope, check_i64)
            });
        }
        if fine.height() == 1 {
            let (fine_ts, _) =
                budget.transient(|scope| self.validate_fine_batch(fine, target_tz, scope))?;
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
            if self.bars().is_none() {
                let (next_state, new_row) = budget.transient(|scope| -> Result<_> {
                    let single = single_row_slice(fine, 0, scope)?;
                    scope.mark_transient();
                    let staged = self.stage_first_bar_inner(
                        &single,
                        Some((target_tz, target_index_name)),
                        scope,
                        &mut check_i64,
                    )?;
                    drop(single);
                    Ok(staged)
                })?;
                self.commit_state(next_state, budget)?;
                return Ok((new_row, false));
            }
            let outcome = self.fold_bar_checked(fine, 0, budget, &mut check_i64)?;
            return Ok(match outcome {
                FoldOutcome::Updated { row, .. } => (row, true),
                FoldOutcome::RolledOver { new_row, .. } => (new_row, false),
            });
        }
        let mut staged = self.clone_untracked();
        let result = budget.transient(|scope| {
            staged.fold_batch_in_place(fine, target_tz, target_index_name, scope, check_i64)
        })?;
        self.commit_state(staged.state, budget)?;
        Ok(result)
    }

    fn fold_batch_in_place(
        &mut self,
        fine: &DataFrame,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
        mut check_i64: impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<(DataFrame, bool)> {
        let (fine_ts, fine_tz) = self.validate_fine_batch(fine, target_tz, budget)?;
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
        if fine.height() == 0 {
            let schema_src = self.raw_bars_or_seed().unwrap_or(fine);
            let empty =
                self.spec
                    .empty_aggregate_frame_on(schema_src, target_tz, target_index_name)?;
            return Ok((empty, false));
        }

        if fine.height() == 1 {
            let had_open = self.bars().is_some();
            let mut scope = budget.scope();
            let outcome = self.fold_bar_on_grid(
                fine,
                0,
                target_tz,
                target_index_name,
                &mut scope,
                &mut check_i64,
            )?;
            scope.commit();
            return Ok(match outcome {
                FoldOutcome::Updated { row, .. } => (row, had_open),
                FoldOutcome::RolledOver { new_row, .. } => (new_row, false),
            });
        }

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
                match self.fold_bar_on_grid(
                    fine,
                    start,
                    target_tz,
                    target_index_name,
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
            let row = agg.current().try_clone()?;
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
                return Err(VolasError::Value(
                    "period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp"
                        .into(),
                ));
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
        let row = agg.current().try_clone()?;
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

    /// Like [`fold_batch_checked`](Self::fold_batch_checked), passing the folded
    /// coarse rows `(rows, replaces_forming)` to `publish` before dropping them.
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
        let mut scope = budget.scope();
        let mut staged = self.clone_untracked();
        let (rows, replaces_forming) = staged
            .fold_batch_in_place(
                fine,
                target_tz,
                target_index_name,
                &mut scope,
                |name, value| check_i64(target, name, value),
            )
            .map_err(&mut map_err)?;
        if rows.height() == 0 {
            drop(rows);
            drop(scope);
            return Ok(());
        }
        let after = staged.retained_bytes();
        let open_rows = staged.state.rows();
        if self.reservation.is_tracked_by(&scope) {
            let prev_bytes = self.reservation.bytes();
            if after > prev_bytes {
                self.reservation
                    .try_resize(&mut scope, open_rows, after, "forming bar state")
                    .map_err(&mut map_err)?;
            }
            if let Err(err) = publish(target, &rows, replaces_forming, &mut scope) {
                if after > prev_bytes {
                    self.reservation.shrink_to(prev_bytes);
                }
                return Err(err);
            }
            drop(rows);
            drop(scope);
            if after < prev_bytes {
                self.reservation.shrink_to(after);
            }
        } else {
            let next_res =
                MemoryReservation::try_reserve(&mut scope, open_rows, after, "forming bar state")
                    .map_err(&mut map_err)?;
            if let Err(err) = publish(target, &rows, replaces_forming, &mut scope) {
                drop(next_res);
                return Err(err);
            }
            drop(rows);
            drop(scope);
            self.reservation = next_res;
        }
        self.state = staged.state;
        Ok(())
    }

    fn fold_bar_on_grid(
        &mut self,
        bar: &DataFrame,
        row: usize,
        target_tz: &Tz,
        target_index_name: Option<&str>,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        let mut scope = budget.scope();
        let single = single_row_slice(bar, row, &mut scope)?;
        scope.mark_transient();
        let outcome = if self.bars().is_none() {
            let (next_state, new_row) = self.stage_first_bar_inner(
                &single,
                Some((target_tz, target_index_name)),
                &mut scope,
                check_i64,
            )?;
            self.state = next_state;
            FoldOutcome::Updated {
                row: new_row,
                replaced_last_fine: false,
            }
        } else {
            self.fold_bar_untracked(&single, 0, &mut scope, check_i64)?
        };
        drop(single);
        scope.commit();
        Ok(outcome)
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
