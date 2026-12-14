//! Cumulation: group fine bars into coarser periods and aggregate.

use std::borrow::Cow;

use volas_core::column::join::ColumnSegment;
use volas_core::materialization::MemoryReservation;
use volas_core::{
    DataFrame, IndexKind, MaterializationPlan, MemoryBudget, Result, RowGroups, SliceMode, Tz,
    VolasError,
};

use crate::agg::AggSpec;
use crate::fold_plan::{
    defer_overflow, frame_output_floor, row_positions, FrameFold, GridLabels, OpenSpare, ROLE,
};
use crate::forming_bar::{
    frame_append_upper_bytes, FormingBar, RunningAggregate, RunningAggregatePlan,
};
use crate::time_frame::{period_key, TimeFrame};

/// A stateful, incremental OHLCV cumulator (the live `cum_append` engine). The
/// currently-open period's bars and running aggregate are owned by a
/// [`FormingBar`] — there is no hidden frame metadata.
pub struct Cumulator {
    tf: TimeFrame,
    spec: AggSpec,
    /// Finalized coarse rows (closed periods).
    closed: Option<DataFrame>,
    /// The still-open (forming) period, or a zero-row raw seed from an empty batch.
    forming: Option<FormingBar>,
    reservation: MemoryReservation,
}

impl Cumulator {
    /// A fresh cumulator for `tf` with aggregation `spec`.
    pub fn new(tf: TimeFrame, spec: AggSpec) -> Self {
        Cumulator {
            tf,
            spec,
            closed: None,
            forming: None,
            reservation: MemoryReservation::untracked(),
        }
    }

    /// Construct and ingest an initial batch, reserving its closed output for
    /// consuming materialization and the first live append. An unrepresentable
    /// open result is reported when requested or closed. An empty datetime batch
    /// keeps its schema without an open period.
    ///
    /// # Errors
    ///
    /// Returns an error if `fine` lacks a strict `DatetimeIndex`, `spec` is incompatible
    /// with `fine`'s columns, aggregation overflows, or allocation fails.
    pub fn from_frame(fine: &DataFrame, tf: TimeFrame, spec: AggSpec) -> Result<Self> {
        let mut cumulator = Self::new(tf, spec);
        if fine.height() == 0 {
            // A one-shot empty result still owns its schema and datetime grid. Live
            // append keeps its non-empty contract; no open period exists to fold yet.
            cumulator.spec.check(fine)?;
            if !matches!(fine.index().kind(), IndexKind::Datetime(..)) {
                return Err(VolasError::Value(
                    "cumulation target must have a DatetimeIndex".into(),
                ));
            }
            let empty = fine.slice_rows(0, 0, SliceMode::ReadOnly)?;
            cumulator.closed = Some(cumulator.spec.empty_aggregate_frame(&empty)?);
            cumulator.forming = Some(FormingBar::from_cumulated(
                tf,
                cumulator.spec.clone(),
                None,
                Some(empty),
            )?);
        } else {
            let mut host = MemoryBudget::host_default();
            cumulator.validate_append_input(fine)?;
            let (closing, next_forming) =
                cumulator.stage_append_general(fine, true, &mut host)?;
            if let Some(rows) = closing {
                match &mut cumulator.closed {
                    Some(closed) => closed.append_new_with_budget(&rows, &mut host)?,
                    None => cumulator.closed = Some(rows),
                }
            }
            cumulator.forming = Some(next_forming);
        }
        Ok(cumulator)
    }

    /// Measured retained allocated bytes currently held by this cumulator
    /// (closed rows plus the open forming period).
    #[doc(hidden)]
    pub fn retained_bytes(&self) -> u128 {
        self.closed
            .as_ref()
            .map_or(0, DataFrame::allocated_bytes)
            .saturating_add(self.forming.as_ref().map_or(0, FormingBar::retained_bytes))
    }

    /// Bytes currently reserved by this cumulator on its budget ledger.
    #[doc(hidden)]
    pub fn reservation_bytes(&self) -> u128 {
        self.reservation.bytes()
    }

    /// Single admit-before-publish reservation owner for [`Cumulator`].
    ///
    /// Admits `upper_bytes` on `budget` before running `op`, then infallibly
    /// shrinks the reservation to `self.retained_bytes()`. On any error from
    /// admission or `op`, `self.reservation` and `budget.committed()` are
    /// restored unchanged (including when `self` was untracked or tracked on a
    /// different budget).
    fn with_atomic_reservation<R>(
        &mut self,
        budget: &mut MemoryBudget,
        rows: usize,
        upper_bytes: u128,
        op: impl FnOnce(&mut Self, &mut MemoryBudget) -> Result<R>,
    ) -> Result<R> {
        if self.reservation.is_tracked_by(budget) {
            let prev_bytes = self.reservation.bytes();
            if upper_bytes > prev_bytes {
                self.reservation
                    .try_resize(budget, rows, upper_bytes, ROLE)?;
            }
            match budget.transient(|scope| op(self, scope)) {
                Ok(out) => {
                    let final_bytes = self.retained_bytes();
                    debug_assert!(
                        final_bytes <= self.reservation.bytes(),
                        "Cumulator retained_bytes ({final_bytes}) exceeded pre-admitted upper bound ({})",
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
            let mut next_res = MemoryReservation::try_reserve(budget, rows, upper_bytes, ROLE)?;
            match budget.transient(|scope| op(self, scope)) {
                Ok(out) => {
                    let final_bytes = self.retained_bytes();
                    debug_assert!(
                        final_bytes <= next_res.bytes(),
                        "Cumulator retained_bytes ({final_bytes}) exceeded pre-admitted upper bound ({})",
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

    fn validate_append_input(&self, fine: &DataFrame) -> Result<()> {
        self.spec.check(fine)?;
        if fine.height() == 0 {
            if let Some(schema_src) = self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed) {
                let _ = schema_src.admit_data_rows(fine)?;
            } else if !matches!(fine.index().kind(), IndexKind::Datetime(..)) {
                return Err(VolasError::Value(
                    "cumulation target must have a DatetimeIndex".into(),
                ));
            }
            return Err(VolasError::Value(
                "the data frame to be appended is empty".into(),
            ));
        }
        Ok(())
    }

    /// Feed fine bars (must have a `DatetimeIndex`). Periods that close are
    /// finalized; the trailing period stays open for the next call. All or nothing:
    /// the closed rows and the next open period are built aside, and the cumulator
    /// takes them only once every step has succeeded, so on an error it is unchanged.
    /// Admits this cumulator's capacity-based RAII reservation on `budget` before
    /// publishing.
    ///
    /// # Errors
    ///
    /// Returns an error if `fine` is empty, lacks a compatible `DatetimeIndex`, has
    /// out-of-order timestamps or schema mismatches, overflows, or fails to allocate.
    pub fn append(&mut self, fine: &DataFrame, budget: &mut MemoryBudget) -> Result<()> {
        self.validate_append_input(fine)?;
        if let (Some(forming), IndexKind::Datetime(ts, _)) =
            (self.forming.as_ref(), fine.index().kind())
        {
            if let (Some(_), Some(prev_row)) = (forming.bars(), forming.current_row()) {
                if ts.len() == 1 {
                    let closed_upper = match &self.closed {
                        Some(closed) => frame_append_upper_bytes(closed, prev_row),
                        None => prev_row.allocated_bytes().saturating_mul(2),
                    };
                    let upper = closed_upper.saturating_add(forming.in_place_step_upper_bytes(fine));
                    let rows = self
                        .closed
                        .as_ref()
                        .map_or(0, DataFrame::height)
                        .saturating_add(1);
                    match self.with_atomic_reservation(budget, rows, upper, |this, scope| {
                        this.append_one(fine, scope)
                    }) {
                        Ok(true) => return Ok(()),
                        // The general fold distinguishes an overflowing open period from
                        // a period that must be finalized before publishing the input.
                        Ok(false) | Err(VolasError::Overflow(_) | VolasError::PrecisionLoss(_)) => {}
                        Err(error) => return Err(error),
                    }
                }
            }
        }

        let (closing, next_forming) =
            budget.transient(|scope| self.stage_append_general(fine, false, scope))?;
        match closing {
            Some(rows_df) => match &self.closed {
                Some(closed) => {
                    let upper = frame_append_upper_bytes(closed, &rows_df)
                        .saturating_add(next_forming.retained_bytes());
                    let rows = closed.height().saturating_add(rows_df.height());
                    self.with_atomic_reservation(budget, rows, upper, |this, scope| {
                        this.closed
                            .as_mut()
                            .expect("checked Some above")
                            .append_new_with_budget(&rows_df, scope)?;
                        this.forming = Some(next_forming);
                        Ok(())
                    })
                }
                None => {
                    let exact = rows_df
                        .allocated_bytes()
                        .saturating_add(next_forming.retained_bytes());
                    let rows = rows_df.height();
                    self.with_atomic_reservation(budget, rows, exact, |this, _| {
                        this.closed = Some(rows_df);
                        this.forming = Some(next_forming);
                        Ok(())
                    })
                }
            },
            None => {
                let exact = self
                    .closed
                    .as_ref()
                    .map_or(0, DataFrame::allocated_bytes)
                    .saturating_add(next_forming.retained_bytes());
                let rows = self.closed.as_ref().map_or(0, DataFrame::height);
                self.with_atomic_reservation(budget, rows, exact, |this, _| {
                    this.forming = Some(next_forming);
                    Ok(())
                })
            }
        }
    }

    fn stage_append_general(
        &self,
        fine: &DataFrame,
        materializing: bool,
        budget: &mut MemoryBudget,
    ) -> Result<(Option<DataFrame>, FormingBar)> {
        let mut scope = budget.scope();
        // raw = the still-open period's bars (or empty seed) + the incoming bars.
        let raw = match self.forming.as_ref() {
            Some(forming) => {
                if let Some(open) = forming.bars() {
                    let mut raw = open.try_clone()?;
                    raw.append_in_window(fine, 0, 0, &mut scope)?;
                    Cow::Owned(raw)
                } else if let Some(empty) = forming.empty_raw_seed() {
                    let mut raw = empty.try_clone()?;
                    raw.append_in_window(fine, 0, 0, &mut scope)?;
                    Cow::Owned(raw)
                } else {
                    Cow::Borrowed(fine)
                }
            }
            None => Cow::Borrowed(fine),
        };

        let (ts, tz): (&[i64], &Tz) = match raw.index().kind() {
            IndexKind::Datetime(v, tz) if raw.index().is_strict_datetime() => (v, tz),
            _ => {
                return Err(VolasError::Value(
                    "cumulation target must have a DatetimeIndex".into(),
                ));
            }
        };

        // Index admission owns the no-NaT / strict-order proof. Cumulation
        // consumes that stored fact instead of rescanning the timeline.
        let runs = PeriodRuns::new(ts, self.tf, tz, &mut scope)?;
        scope.mark_transient();
        let (closing, open_bars, aggregate) =
            CumulatePlan::new(&raw, &runs, &self.spec, materializing, &scope)?.execute(
                &mut scope,
                &self.spec,
                self.tf,
                tz,
            )?;

        let next_forming =
            FormingBar::from_parts(self.tf, self.spec.clone(), Some(open_bars), None, aggregate)?;
        drop(runs);
        drop(raw);
        scope.commit();
        Ok((closing, next_forming))
    }

    /// The live path never clones or scans the raw open period. Invalid / bulk
    /// feeds take the general transactional path, retaining its error ordering.
    fn append_one(&mut self, fine: &DataFrame, budget: &mut MemoryBudget) -> Result<bool> {
        let Some(forming) = self.forming.as_mut() else {
            return Ok(false);
        };
        if forming.bars().is_none() || forming.current_row().is_none() {
            return Ok(false);
        }
        let IndexKind::Datetime(ts, _) = fine.index().kind() else {
            return Ok(false);
        };
        if ts.len() != 1 {
            return Ok(false);
        }
        let closed = &mut self.closed;
        forming.fold_bar_with_rollover(fine, 0, budget, |prev_row, budget| match closed {
            Some(closed) => closed.append_new_with_budget(prev_row, budget),
            None => {
                *closed = Some(prev_row.try_clone()?);
                Ok(())
            }
        })?;
        Ok(true)
    }

    /// The current cumulated frame: closed periods plus the open period
    /// aggregated as the (live) last row. Admitted transiently against `budget`
    /// (detached snapshots do not hold a persistent reservation).
    ///
    /// # Errors
    ///
    /// Returns an error if aggregating the open period fails or allocating the snapshot fails.
    pub fn frame(&self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        budget.transient(|scope| {
            let open_coarse = self.last(scope)?;
            match (&self.closed, open_coarse) {
                (Some(closed), Some(open)) => {
                    scope.mark_transient();
                    let out = concat_snapshot(closed, &open, scope)?;
                    drop(open);
                    Ok(out)
                }
                (Some(closed), None) => {
                    let bytes = (closed.width() as u128)
                        .saturating_mul(std::mem::size_of::<volas_core::Column>() as u128);
                    scope.charge_persistent(closed.width(), bytes, ROLE)?;
                    let out = closed.try_clone()?;
                    scope.check_transient(out.height(), out.allocated_bytes(), ROLE)?;
                    Ok(out)
                }
                (None, Some(open)) => Ok(open),
                (None, None) => DataFrame::new(Vec::new(), Vec::new(), None),
            }
        })
    }

    /// Consume the output buffers, retaining the [`FormingBar`] for a caller
    /// that will continue the live series. Moves closed buffers without
    /// snapshot COW; `from_frame` reserves room for the forming row and live
    /// append. Errors from the open period retain `last`'s timing. Transfers
    /// persistent reservation to the returned [`FormingBar`] (if any) and
    /// admits the detached frame transiently.
    ///
    /// # Errors
    ///
    /// Returns an error if materializing or appending the open period fails.
    pub fn into_parts(self, budget: &mut MemoryBudget) -> Result<(DataFrame, Option<FormingBar>)> {
        let open_coarse = self.last(budget)?;
        let Self {
            closed,
            mut forming,
            reservation,
            ..
        } = self;
        let frame = budget.transient(|scope| -> Result<DataFrame> {
            match (closed, open_coarse) {
                (Some(mut closed), Some(coarse)) => {
                    scope.mark_transient();
                    closed.append_new_with_budget(&coarse, scope)?;
                    drop(coarse);
                    Ok(closed)
                }
                (Some(closed), None) => Ok(closed),
                (None, Some(coarse)) => Ok(coarse),
                (None, None) => DataFrame::new(Vec::new(), Vec::new(), None),
            }
        })?;
        if let Some(fb) = forming.as_mut() {
            let next_res = if reservation.is_tracked_by(budget) {
                let mut res = reservation;
                res.shrink_to(fb.retained_bytes());
                res
            } else {
                drop(reservation);
                let rows = fb.bars().map_or(0, DataFrame::height);
                MemoryReservation::try_reserve(budget, rows, fb.retained_bytes(), "forming bar")?
            };
            fb.adopt_reservation(next_res);
        } else {
            drop(reservation);
        }
        Ok((frame, forming))
    }

    /// Consume a one-shot cumulator without snapshotting its closed history.
    /// Releases this cumulator's reservation on `budget` and admits the returned
    /// detached frame transiently.
    ///
    /// # Errors
    ///
    /// Returns an error if materializing or appending the open period fails.
    pub fn into_frame(self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let (frame, forming) = self.into_parts(budget)?;
        drop(forming);
        Ok(frame)
    }

    /// The current open period aggregated into a single (live) coarse bar, or
    /// `None` if nothing is open. O(columns) for a valid open aggregate. Admitted
    /// transiently against `budget` (detached snapshots do not hold a persistent
    /// reservation).
    ///
    /// # Errors
    ///
    /// Returns an error if aggregating the open period fails (for example on numeric
    /// overflow or precision loss).
    pub fn last(&self, budget: &mut MemoryBudget) -> Result<Option<DataFrame>> {
        let Some(forming) = &self.forming else {
            return Ok(None);
        };
        budget.transient(|scope| {
            let out = if let Some(row) = forming.current_row() {
                let bytes = (row.width() as u128)
                    .saturating_mul(std::mem::size_of::<volas_core::Column>() as u128);
                scope.charge_persistent(row.width(), bytes, ROLE)?;
                row.try_clone()?
            } else if let Some(bars) = forming.bars() {
                aggregate_period_named(
                    bars,
                    &self.spec,
                    self.tf,
                    &bars.index().tz(),
                    bars.index().name(),
                    scope,
                )?
            } else {
                return Ok(None);
            };
            scope.check_transient(out.height(), out.allocated_bytes(), ROLE)?;
            Ok(Some(out))
        })
    }

    /// The still-open period's [`FormingBar`] (`None` before any batch or
    /// empty seed).
    pub fn forming_bar(&self) -> Option<&FormingBar> {
        self.forming.as_ref()
    }
}

/// Build a read-only exact-capacity snapshot concatenating `closed` and `open`
/// in a single `MaterializationPlan` (no geometric doubling, no duplicate
/// transient admission).
fn concat_snapshot(
    closed: &DataFrame,
    open: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let total_rows = closed
        .height()
        .checked_add(open.height())
        .ok_or_else(|| VolasError::Overflow("cumulated frame height overflow".into()))?;
    let (closed_ts, tz) = match closed.index().kind() {
        IndexKind::Datetime(ts, tz) => (ts.as_slice(), tz),
        _ => {
            return Err(VolasError::Value(
                "cumulation target must have a DatetimeIndex".into(),
            ));
        }
    };
    let open_ts = match open.index().kind() {
        IndexKind::Datetime(ts, _) => ts.as_slice(),
        _ => {
            return Err(VolasError::Value(
                "cumulation target must have a DatetimeIndex".into(),
            ));
        }
    };
    let width = closed.width();
    let mut mat = MaterializationPlan::new(ROLE, total_rows);
    let cols_slot = mat.push(
        volas_core::BufferKind::RawWords {
            count: width,
            elem_bytes: std::mem::size_of::<volas_core::Column>(),
        },
        volas_core::SharingMode::Owned,
        volas_core::Lifetime::Persistent,
    );
    let idx_slot = mat.push(
        volas_core::BufferKind::RawWords {
            count: total_rows,
            elem_bytes: std::mem::size_of::<i64>(),
        },
        volas_core::SharingMode::Owned,
        volas_core::Lifetime::Persistent,
    );
    let mut plans = volas_core::reserve_rows(width, "snapshot column plans")?;
    for (c_col, o_col) in closed.columns().iter().zip(open.columns()) {
        let segs = [
            ColumnSegment::Slice(c_col, 0..c_col.len()),
            ColumnSegment::Slice(o_col, 0..o_col.len()),
        ];
        let plan = volas_core::Column::plan_join_segments(&segs, c_col.dtype())?;
        let slot = mat.push(
            plan.buffer_kind(),
            volas_core::SharingMode::Owned,
            volas_core::Lifetime::Persistent,
        );
        plans.push((plan, slot));
    }
    let mut scope = budget.scope();
    let mut admitted = mat.admit(&mut scope)?;
    let mut ts = admitted.alloc_vec::<i64>(idx_slot, total_rows)?;
    ts.extend_from_slice(closed_ts);
    ts.extend_from_slice(open_ts);
    let index = volas_core::Index::new(
        closed.index().name().map(str::to_owned),
        IndexKind::Datetime(ts.into(), tz.clone()),
    )?;
    let mut columns = admitted.alloc_vec::<volas_core::Column>(cols_slot, width)?;
    for ((c_col, o_col), (plan, slot)) in closed.columns().iter().zip(open.columns()).zip(plans) {
        let segs = [
            ColumnSegment::Slice(c_col, 0..c_col.len()),
            ColumnSegment::Slice(o_col, 0..o_col.len()),
        ];
        columns.push(volas_core::Column::join_segments_admitted(
            &segs,
            plan,
            &mut admitted,
            slot,
        )?);
    }
    admitted.finish();
    scope.commit();
    closed.same_schema(columns, index)
}

/// One-shot resample of `df` (must have a `DatetimeIndex`) into `tf` periods.
///
/// # Errors
///
/// Returns an error if `df` lacks a `DatetimeIndex`, `spec` is incompatible with `df`,
/// aggregation overflows, or allocation fails.
pub fn cumulate(df: &DataFrame, tf: TimeFrame, spec: &AggSpec) -> Result<DataFrame> {
    Cumulator::from_frame(df, tf, spec.clone())?.into_frame(&mut MemoryBudget::host_default())
}

/// Split a sorted timestamp slice into `[start, end)` runs of the same period
/// (equal [`TimeFrame::period_start`] on `tz`'s local grid).
struct PeriodRuns {
    keys: Vec<i64>,
    starts: Vec<usize>,
    kept: Vec<usize>,
}

impl PeriodRuns {
    fn new(ts: &[i64], tf: TimeFrame, tz: &Tz, budget: &mut MemoryBudget) -> Result<Self> {
        let kept = row_positions(ts.len(), budget)?;
        let mut runs = Self {
            keys: Vec::new(),
            starts: Vec::new(),
            kept,
        };
        let mut cursor = tf.period_cursor(tz);
        for (i, &stamp) in ts.iter().enumerate() {
            let key = cursor.period_start(stamp)?;
            if runs.keys.last() != Some(&key) {
                reserve_run(&mut runs.keys, budget)?;
                reserve_run(&mut runs.starts, budget)?;
                runs.keys.push(key);
                runs.starts.push(i);
            }
        }
        Ok(runs)
    }

    fn groups(&self, count: usize, raw_height: usize) -> Result<RowGroups<'_>> {
        RowGroups::from_offsets(
            &self.kept[..self.starts[count]],
            &self.starts[..=count],
            raw_height,
        )
        .map_err(|(_, error)| error)
    }
}

fn reserve_run<T>(values: &mut Vec<T>, budget: &mut MemoryBudget) -> Result<()> {
    if values.len() == values.capacity() {
        let old_cap = values.capacity();
        let capacity = old_cap.saturating_mul(2).max(4);
        let added = capacity - old_cap;
        let elem_bytes = std::mem::size_of::<T>();
        let mut mat = MaterializationPlan::new(ROLE, capacity);
        let slot = mat.push(
            volas_core::BufferKind::RawWords { count: capacity, elem_bytes },
            volas_core::SharingMode::Owned,
            volas_core::Lifetime::Transient { stage: 0 },
        );
        // The current allocation is released by a successful reservation; the
        // transient plan enforces peak (old + new) while only the added growth
        // remains committed.
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let growth = volas_core::BufferKind::RawWords { count: added, elem_bytes }.bytes();
        scope.charge_persistent(added, growth, ROLE)?;
        admitted.reserve_existing(slot, values, added)?;
        admitted.finish();
        scope.commit();
    }
    Ok(())
}

struct CumulatePlan<'g, 's> {
    mat: MaterializationPlan,
    closing: Option<(FrameFold<'g, 's>, GridLabels<'g>)>,
    open: volas_core::FrameSlicePlan<'s>,
    aggregate: RunningAggregatePlan<'g, 's>,
    source: &'s DataFrame,
}

impl<'g, 's> CumulatePlan<'g, 's> {
    fn new(
        raw: &'s DataFrame,
        runs: &'g PeriodRuns,
        spec: &AggSpec,
        materializing: bool,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let closed = runs.keys.len() - 1;
        let start = runs.starts[closed];
        let mut mat = MaterializationPlan::new(ROLE, closed + raw.height() - start);
        let closing = if closed != 0 {
            let groups = runs.groups(closed, raw.height())?;
            let capacity = if materializing {
                (closed * 2).max(4)
            } else {
                closed
            };
            let labels = GridLabels::new(&mut mat, &runs.keys[..closed], capacity);
            let spare = materializing.then(|| {
                let open_rows = raw.height() - start;
                let raw_bytes = frame_output_floor(raw, open_rows, |_, dtype| dtype)
                    + raw.index().slice_bytes(start, raw.height());
                OpenSpare {
                    closed_groups: closed,
                    rows: closed,
                    open: start..raw.height(),
                    coexisting_bytes: raw_bytes
                        + RunningAggregatePlan::output_floor(raw, spec),
                    budget,
                }
            });
            let fold = FrameFold::new(&mut mat, raw, groups, spec, spare)?;
            fold.check()?;
            Some((fold, labels))
        } else {
            None
        };
        let open = raw.plan_owned_slice(start, raw.height(), &mut mat);
        let aggregate = RunningAggregatePlan::new(
            &mut mat,
            raw,
            &runs.kept[start..],
            runs.keys[closed..].first_chunk::<1>().unwrap(),
            spec,
        )?;
        Ok(Self {
            mat,
            closing,
            open,
            aggregate,
            source: raw,
        })
    }

    fn execute(
        self,
        budget: &mut MemoryBudget,
        spec: &AggSpec,
        tf: TimeFrame,
        tz: &Tz,
    ) -> Result<(Option<DataFrame>, DataFrame, Option<RunningAggregate>)> {
        let mut budget = budget.scope();
        let mut admitted = self.mat.admit(&mut budget)?;
        let name = self.source.index().name();
        let closing = match self.closing {
            Some((fold, labels)) => {
                Some(fold.execute(labels.execute(name, tz, &mut admitted)?, &mut admitted)?)
            }
            None => None,
        };
        let open = self
            .open
            .execute(&mut admitted, name.map(str::to_owned), tz.clone())?;
        let last_ts = match open.index().kind() {
            IndexKind::Datetime(ts, _) => ts[ts.len() - 1],
            _ => unreachable!("an open period has a DatetimeIndex"), // LCOV_EXCL_LINE
        };
        let aggregate = self
            .aggregate
            .execute(&mut admitted, spec, tf, tz, last_ts, &mut budget);
        let aggregate = defer_overflow(aggregate)?;
        if aggregate.is_some() {
            admitted.finish();
        }
        budget.commit();
        Ok((closing, open, aggregate))
    }
}

/// Aggregate one period's raw bars into a single coarse row (1-row frame) on the
/// period grid of `tz` — the zone that owns the grid (a tf frame's own zone, never
/// an incoming bar's). The index label is the period's grid **start**,
/// [`TimeFrame::period_start`] of the first raw timestamp (every TimeFrame has a
/// fixed grid origin and a bar's label is origin + n·delta, e.g. a 15-minute bar labels :00/:15/:30/:45 — never the first
/// raw timestamp, which can sit anywhere inside the period), in `tz`.
///
/// # Errors
///
/// Returns an error if `bars` is empty or lacks a `DatetimeIndex`, `spec` is incompatible,
/// period bucketing overflows, or allocation fails.
pub fn aggregate_period(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
) -> Result<DataFrame> {
    aggregate_period_named(
        period,
        spec,
        tf,
        tz,
        period.index().name(),
        &mut MemoryBudget::host_default(),
    )
}

pub(crate) fn aggregate_period_named(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    spec.check(period)?;
    let key = [period_key(period, tf, tz)?];
    let mut scope = budget.scope();
    let positions = row_positions(period.height(), &mut scope)?;
    scope.mark_transient();
    let groups = RowGroups::single(&positions, period.height()).map_err(|(_, error)| error)?;
    let mut mat = MaterializationPlan::new(ROLE, 1);
    let fold = FrameFold::new(&mut mat, period, groups, spec, None)?;
    fold.check()?;
    let labels = GridLabels::new(&mut mat, &key, 1);
    let mut admitted = mat.admit(&mut scope)?;
    let output = fold.execute(labels.execute(name, tz, &mut admitted)?, &mut admitted)?;
    admitted.finish();
    drop(positions);
    scope.commit();
    Ok(output)
}

#[cfg(test)]
mod tests;
