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
use crate::forming_bar::{FormingBar, RowLanding, RunningAggregate, RunningAggregatePlan};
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
            reservation: MemoryReservation::default(),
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
        let mut host = MemoryBudget::host_default();
        if fine.height() == 0 {
            // A one-shot empty result still owns its schema and datetime grid. Live
            // append keeps its non-empty contract; no open period exists to fold yet.
            cumulator.spec.check(fine)?;
            if !matches!(fine.index().kind(), IndexKind::Datetime(..)) {
                return Err(VolasError::Value(
                    "cumulation target must have a DatetimeIndex".into(),
                ));
            }
            cumulator.reservation = MemoryReservation::try_reserve(
                &mut host, 0, fine.allocated_bytes(), ROLE,
            )?;
            let empty = fine.slice_rows(0, 0, SliceMode::ReadOnly)?;
            cumulator.closed = Some(cumulator.spec.empty_aggregate_frame(&empty)?);
            cumulator.forming = Some(FormingBar::from_parts(
                tf,
                cumulator.spec.clone(),
                None,
                Some(empty),
                None,
            )?);
        } else {
            cumulator.validate_append_input(fine)?;
            host.transient(|scope| -> Result<()> {
                let (closing, next_forming) = cumulator.stage_append_general(fine, true, scope)?;
                if let Some(rows) = closing {
                    match &mut cumulator.closed {
                        Some(closed) => closed.append_new_with_budget(&rows, scope)?,
                        None => cumulator.closed = Some(rows),
                    }
                }
                cumulator.forming = Some(next_forming);
                Ok(())
            })?;
        }
        let retained = cumulator.retained_bytes();
        cumulator.reservation.try_resize(&mut host, fine.height(), retained, ROLE)?;
        Ok(cumulator)
    }

    /// Measured retained allocated bytes currently held by this cumulator
    /// (closed rows plus the open forming period).
    #[doc(hidden)]
    pub fn retained_bytes(&self) -> u128 {
        let closed = self.closed.as_ref();
        self.forming.as_ref().map_or_else(
            || closed.map_or(0, DataFrame::allocated_bytes),
            |forming| forming.retained_with_closed(closed),
        )
    }

    /// Bytes currently reserved by this cumulator on its budget ledger.
    #[doc(hidden)]
    pub fn reservation_bytes(&self) -> u128 {
        self.reservation.bytes()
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
        match self.append_one(fine, budget) {
            Ok(true) => return Ok(()),
            // Rebuild the affected period to distinguish an overflowing open period
            // from a closed period whose output must be representable.
            Ok(false) | Err(VolasError::Overflow(_) | VolasError::PrecisionLoss(_)) => {}
            Err(error) => return Err(error),
        }

        let resident = self.retained_bytes();
        let (closing, next_forming) = budget.transient(|scope| {
            if !self.reservation.is_tracked_by(scope) {
                let mut baseline = scope.scope();
                baseline.charge_persistent(fine.height(), resident, ROLE)?;
                self.stage_append_general(fine, false, &mut baseline)
            } else {
                self.stage_append_general(fine, false, scope)
            }
        })?;
        publish_cumulation(
            &mut self.closed, closing.map(Cow::Owned), next_forming.retained_bytes(), resident,
            &mut self.reservation, budget,
        )?;
        self.forming = Some(next_forming);
        Ok(())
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

    /// Fold a single admitted tick through the open period's checkpoint.
    /// Bulk feeds take the general path with deferred open-period overflow.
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
        forming.fold_cumulated(fine, &mut self.reservation, &mut self.closed, budget)?;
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

    /// Move the closed frame and materialize the open period as in [`Self::last`].
    /// Appending the open row admits any growth against `budget`. The returned
    /// frame is detached. A returned [`FormingBar`] keeps its own retained
    /// reservation, transferred from this cumulator to `budget`.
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
            let mut reservation = reservation;
            let bytes = fb.retained_bytes();
            let rows = fb.bars().map_or(0, DataFrame::height);
            let stage = reservation.stage_growth(budget, rows, bytes, "forming bar")?;
            reservation.commit_stage(stage, bytes, rows, "forming bar")?;
            fb.adopt_reservation(reservation);
        }
        Ok((frame, forming))
    }

    /// Consume the closed history and append the open period as in [`Self::into_parts`].
    /// The detached frame survives the forming period and its reservation.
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

/// Publish closed rows and admit the new open period on the cumulator's ledger.
pub(crate) fn publish_cumulation(
    closed: &mut Option<DataFrame>,
    closing: Option<Cow<'_, DataFrame>>,
    open_bytes: u128,
    resident: u128,
    reservation: &mut MemoryReservation,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let closed_bytes = closed.as_ref().map_or(0, DataFrame::allocated_bytes);
    let mut scope = budget.scope();
    if !reservation.is_tracked_by(&scope) {
        scope.charge_persistent(0, resident, ROLE)?;
    }
    let mut preparation = scope.scope();
    let closing_bytes = closing.as_deref().map_or(0, DataFrame::allocated_bytes);
    let new_closing_bytes = match &closing {
        Some(Cow::Owned(_)) => closing_bytes,
        _ => 0,
    };
    let rows = closed.as_ref().map_or(0, DataFrame::height)
        .saturating_add(closing.as_deref().map_or(0, DataFrame::height));
    preparation.charge_persistent(rows, open_bytes + new_closing_bytes, ROLE)?;

    if let (Some(target), Some(incoming)) = (&mut *closed, &closing) {
        // The cumulation plan emits complete schema-ordered, strictly later
        // rows. The index proof binds their labels to the closed prefix.
        let plan = target.index().admit_input(incoming.index())?.row_plan(0, 0)?;
        let landing = RowLanding::new(target, incoming, plan)?.prepare(&mut preparation)?;
        let after = open_bytes + landing.retained_bytes();
        let peak = resident + preparation.added_bytes();
        drop(preparation);
        drop(scope);
        let stage = reservation.stage_growth(budget, rows, peak.max(after), ROLE)?;
        reservation.commit_stage(stage, after, rows, ROLE)?;
        landing.land();
    } else {
        let after = closed_bytes + open_bytes + closing_bytes;
        let peak = (resident + open_bytes + new_closing_bytes).max(after);
        let closing = closing.map(|row| match row {
            Cow::Owned(row) => Ok(row),
            Cow::Borrowed(row) => row.try_clone(),
        }).transpose()?;
        drop(preparation);
        drop(scope);
        let stage = reservation.stage_growth(budget, rows, peak, ROLE)?;
        reservation.commit_stage(stage, after, rows, ROLE)?;
        if closing.is_some() {
            *closed = closing;
        }
    }
    Ok(())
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
        .ok_or_else(|| volas_core::materialization::capacity_overflow("cumulated frame height"))?;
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
