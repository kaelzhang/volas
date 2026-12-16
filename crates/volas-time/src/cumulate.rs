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
use crate::fold_input::RowLanding;
use crate::forming_bar::{clone_frame, FormingBar, FormingState, RunningAggregate, RunningAggregatePlan};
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
        Self::from_frame_in_budget(fine, tf, spec, &mut MemoryBudget::host_default())
    }

    /// Construct and ingest the initial batch on the caller's ledger.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid input schema or index, aggregation overflow,
    /// or a memory refusal.
    pub fn from_frame_in_budget(
        fine: &DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut cumulator = Self::new(tf, spec);
        cumulator.spec.check(fine)?;
        cumulation_index(fine)?;
        let mut scope = budget.scope();
        let (closed, forming) = (|scope: &mut volas_core::BudgetScope<'_>| {
            let source_bytes = DataFrame::allocated_union_bytes_in_budget([fine], scope)?;
            scope.charge_persistent(fine.height(), source_bytes, ROLE)?;
            if fine.height() != 0 {
                return cumulator.stage_append_general(fine, true, scope);
            }
            let empty = fine.slice_rows_in_budget(0, 0, SliceMode::ReadOnly, scope)?;
            let closed = cumulator.spec.empty_aggregate_frame(&empty, scope)?;
            let forming = FormingBar::from_admitted(
                tf, cumulator.spec.clone(), FormingState::EmptySeed(empty),
            );
            Ok((Some(closed), forming))
        })(&mut scope)?;
        let retained = forming.measure_with_closed(closed.as_ref(), &mut scope)?;
        cumulator.reservation.publish_from_scope(
            scope, fine.height(), retained, retained, ROLE, |_| Ok::<_, VolasError>(()),
        )?;
        cumulator.closed = closed;
        cumulator.forming = Some(forming);
        Ok(cumulator)
    }

    /// Measured retained allocated bytes currently held by this cumulator
    /// (closed rows plus the open forming period).
    #[doc(hidden)]
    pub fn retained_bytes_in_budget(&self, budget: &mut MemoryBudget) -> Result<u128> {
        match &self.forming {
            Some(forming) => forming.measure_with_closed(self.closed.as_ref(), budget),
            None => DataFrame::allocated_union_bytes_in_budget(&self.closed, budget),
        }
    }

    /// Bytes currently reserved by this cumulator on its budget ledger.
    #[doc(hidden)]
    pub fn reservation_bytes(&self) -> u128 {
        self.reservation.bytes()
    }

    fn validate_append_input(&self, fine: &DataFrame, budget: &mut MemoryBudget) -> Result<()> {
        let raw = self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed);
        // The first input binds the aggregation spec. A seeded cumulator admits
        // later inputs against the raw schema, with absent columns filled as NA.
        if raw.is_none() {
            self.spec.check(fine)?;
        }
        if fine.height() == 0 {
            if let Some(raw) = raw {
                budget.transient(|scope| raw.plan_append_in_window(fine, 0, 0, scope).map(drop))?;
            } else {
                cumulation_index(fine)?;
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
        self.validate_append_input(fine, budget)?;
        match self.append_one(fine, budget) {
            Ok(true) => return Ok(()),
            // Rebuild the affected period to distinguish an overflowing open period
            // from a closed period whose output must be representable.
            Ok(false) | Err(VolasError::Overflow(_) | VolasError::PrecisionLoss(_)) => {}
            Err(error) => return Err(error),
        }

        let resident = self.retained_bytes_in_budget(budget)?;
        let mut scope = budget.scope();
        if !self.reservation.is_tracked_by(&scope) {
            scope.charge_persistent(fine.height(), resident, ROLE)?;
        }
        let (closing, next_forming) = self.stage_append_general(fine, false, &mut scope)?;
        publish_cumulation(
            &mut self.closed, closing.map(Cow::Owned), next_forming.state(),
            self.forming.as_ref().map(FormingBar::state), &mut self.reservation, scope,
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
        let raw = match self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed) {
            Some(held) => {
                let mut raw = clone_frame(held, &mut scope, ROLE)?;
                raw.append_in_window(fine, 0, 0, &mut scope)?;
                Cow::Owned(raw)
            }
            None => Cow::Borrowed(fine),
        };
        let (ts, tz) = cumulation_index(&raw)?;

        // Index admission owns the no-NaT / strict-order proof. Cumulation
        // consumes that stored fact instead of rescanning the timeline.
        let runs = PeriodRuns::new(ts, self.tf, tz, &mut scope)?;
        scope.mark_transient();
        let (closing, open_bars, aggregate) =
            CumulatePlan::new(&raw, &runs, &self.spec, materializing, &mut scope)?.execute(
                &mut scope,
                &self.spec,
                self.tf,
                tz,
            )?;

        let key = *runs.keys.last().expect("non-empty cumulation has a period");
        let next_forming = FormingBar::from_admitted(
            self.tf, self.spec.clone(),
            FormingState::Open { bars: open_bars, key, aggregate },
        );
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
            self.admit_output_inputs(true, false, scope)?;
            let open = self.materialize_last(false, scope)?;
            match (&self.closed, open) {
                (Some(closed), Some(open)) => concat_snapshot(closed, &open, scope),
                (Some(closed), None) => clone_frame(closed, scope, ROLE),
                (None, Some(open)) => Ok(open),
                (None, None) => DataFrame::new(Vec::new(), Vec::new(), None),
            }
        })
    }

    /// Consume the cumulator and return its detached frame and live open holder.
    /// The returned forming bar keeps its own retained reservation on `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if materializing or appending the open period fails,
    /// or if the caller cannot reserve the returned forming bar.
    pub fn into_parts(self, budget: &mut MemoryBudget) -> Result<(DataFrame, Option<FormingBar>)> {
        self.into_output(true, budget)
    }

    /// Consume the cumulator and return its detached frame.
    ///
    /// # Errors
    ///
    /// Returns an error if materializing or appending the open period fails.
    pub fn into_frame(self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        self.into_output(false, budget).map(|(frame, _)| frame)
    }

    fn into_output(
        mut self,
        keep_forming: bool,
        budget: &mut MemoryBudget,
    ) -> Result<(DataFrame, Option<FormingBar>)> {
        let mut scope = budget.scope();
        let frame = (|scope: &mut volas_core::BudgetScope<'_>| {
            self.admit_output_inputs(true, keep_forming, scope)?;
            let open = self.materialize_last(keep_forming, scope)?;
            if !keep_forming {
                self.forming = None;
                // The open result and closed history are the only buffers left.
                if self.reservation.is_tracked_by(scope) {
                    let bytes = DataFrame::allocated_union_bytes_in_budget(
                        self.closed.iter().chain(open.as_ref()), scope,
                    )?;
                    self.reservation.shrink_to(bytes);
                }
            }
            match (self.closed.take(), open) {
                (Some(mut closed), Some(open)) => {
                    closed.append_new_with_budget(&open, scope)?;
                    Ok(closed)
                }
                (Some(closed), None) => Ok(closed),
                (None, Some(open)) => Ok(open),
                (None, None) => DataFrame::new(Vec::new(), Vec::new(), None),
            }
        })(&mut scope)?;
        if let Some(forming) = &mut self.forming {
            let bytes = forming.measure_with_closed(None, &mut scope)?;
            let count = forming.bars().map_or(0, DataFrame::height);
            self.reservation.publish_from_scope(
                scope, count, bytes, bytes, "forming bar", |_| Ok::<_, VolasError>(()),
            )?;
            forming.adopt_reservation(self.reservation);
        }
        Ok((frame, self.forming))
    }

    /// The current open period aggregated into a single (live) coarse bar, or
    /// `None` if nothing is open. O(columns) for a valid open aggregate.
    /// The detached snapshot is admitted transiently against `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if aggregating the open period fails (for example on numeric
    /// overflow or precision loss) or if allocation is refused.
    pub fn last(&self, budget: &mut MemoryBudget) -> Result<Option<DataFrame>> {
        budget.transient(|scope| {
            self.admit_output_inputs(false, false, scope)?;
            self.materialize_last(false, scope)
        })
    }

    /// Same-ledger readers already cover their resident inputs. Import only the
    /// source buffers read by the output operation on a foreign ledger.
    fn admit_output_inputs(
        &self,
        include_closed: bool,
        keep_forming: bool,
        scope: &mut volas_core::BudgetScope<'_>,
    ) -> Result<()> {
        if self.reservation.is_tracked_by(scope) {
            return Ok(());
        }
        let closed = self.closed.as_ref().filter(|_| include_closed);
        let current = self.forming.as_ref().and_then(FormingBar::current_row);
        let bytes = match &self.forming {
            Some(forming) if keep_forming => forming.measure_with_closed(closed, scope)?,
            _ => DataFrame::allocated_union_bytes_in_budget(closed.into_iter().chain(current), scope)?,
        };
        scope.charge_persistent(1, bytes, ROLE)
    }

    fn materialize_last(&self, keep_forming: bool, scope: &mut volas_core::BudgetScope<'_>) -> Result<Option<DataFrame>> {
        let Some(forming) = &self.forming else {
            return Ok(None);
        };
        if let Some(row) = forming.current_row() {
            return clone_frame(row, scope, ROLE).map(Some);
        }
        let Some(bars) = forming.bars() else {
            return Ok(None);
        };
        let mut replay = scope.scope();
        if !keep_forming && !self.reservation.is_tracked_by(&replay) {
            let bytes = DataFrame::allocated_union_bytes_in_budget([bars], &mut replay)?;
            replay.charge_persistent(bars.height(), bytes, ROLE)?;
        }
        let result = aggregate_bound_period(
            bars, &self.spec, self.tf, &bars.index().tz(), bars.index().name(), &mut replay,
        )?;
        let bytes = DataFrame::allocated_union_bytes_in_budget([&result], &mut replay)?;
        replay.commit_net(result.height(), bytes, ROLE)?;
        Ok(Some(result))
    }

    /// The forming holder, if seeded. A new cumulator returns `None`.
    /// An empty datetime batch returns `Some` with its raw schema seed. Its first
    /// fine bar opens the period and produces the first row of the coarse frame.
    /// When a period is open, the holder carries its fine bars.
    pub fn forming_bar(&self) -> Option<&FormingBar> {
        self.forming.as_ref()
    }
}

/// Publish closed rows and admit the new open period on the cumulator's ledger.
pub(crate) fn publish_cumulation(
    closed: &mut Option<DataFrame>,
    closing: Option<Cow<'_, DataFrame>>,
    next: &FormingState,
    original: Option<&FormingState>,
    reservation: &mut MemoryReservation,
    mut scope: volas_core::BudgetScope<'_>,
) -> Result<()> {
    let closing_frame = closing.as_deref();
    let count = closed.as_ref().map_or(0, DataFrame::height)
        .saturating_add(closing_frame.map_or(0, DataFrame::height));
    let output = closed.iter().chain(closing_frame);
    let present = match original {
        Some(original) => original.allocation_bytes(Some(next), output, &mut scope)?,
        None => next.allocation_bytes(None, output, &mut scope)?,
    };
    let covered = reservation.covered_bytes(&scope);
    scope.charge_persistent(count, present.saturating_sub(covered + scope.added_bytes()), ROLE)?;

    if let (Some(target), Some(incoming)) = (&mut *closed, closing_frame) {
        let open_bytes = next.allocation_bytes(None, None, &mut scope)?;
        let landing = RowLanding::for_raw(target, incoming)?;
        let (extra, closed_retained) = landing.quote(&mut scope)?;
        let mut prepared = landing.prepare(&mut scope)?;
        prepared.retain_prepared_charge();
        let after = open_bytes + closed_retained;
        let peak = present.saturating_add(extra).max(after);
        reservation.publish_from_scope(scope, count, peak, after, ROLE, |_| Ok::<_, VolasError>(()))?;
        prepared.land();
    } else {
        let after = next.allocation_bytes(None, closed.as_ref().or(closing_frame), &mut scope)?;
        let new_closed = match closing {
            Some(Cow::Owned(row)) => Some(row),
            Some(Cow::Borrowed(row)) => Some(clone_frame(row, &mut scope, ROLE)?),
            None => None,
        };
        reservation.publish_from_scope(scope, count, present, after, ROLE, |_| Ok::<_, VolasError>(()))?;
        if new_closed.is_some() {
            *closed = new_closed;
        }
    }
    Ok(())
}

fn cumulation_index(frame: &DataFrame) -> Result<(&[i64], &Tz)> {
    crate::time_frame::require_datetime(frame.index(), true, "cumulation target must have a DatetimeIndex")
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
    let (closed_ts, tz) = cumulation_index(closed)?;
    let (open_ts, _) = cumulation_index(open)?;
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
    closed.same_schema(columns, volas_core::index::SharedIndex::try_new(index)?)
}

/// One-shot resample of `df` (must have a `DatetimeIndex`) into `tf` periods.
///
/// # Errors
///
/// Returns an error if `df` lacks a `DatetimeIndex`, `spec` is incompatible with `df`,
/// aggregation overflows, or allocation fails.
pub fn cumulate(df: &DataFrame, tf: TimeFrame, spec: &AggSpec) -> Result<DataFrame> {
    let mut budget = MemoryBudget::host_default();
    Cumulator::from_frame_in_budget(df, tf, spec.clone(), &mut budget)?.into_frame(&mut budget)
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
        let capacity = old_cap.checked_mul(2)
            .ok_or_else(|| volas_core::materialization::capacity_overflow("period runs"))?
            .max(4);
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
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let closed = runs.keys.len() - 1;
        let start = runs.starts[closed];
        let mut mat = MaterializationPlan::new(ROLE, closed + raw.height() - start);
        let closing = if closed != 0 {
            let groups = runs.groups(closed, raw.height())?;
            let capacity = if materializing {
                closed.checked_mul(2)
                    .ok_or_else(|| volas_core::materialization::capacity_overflow("closed periods"))?
                    .max(4)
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
                }
            });
            let fold = FrameFold::new(&mut mat, raw, groups, spec, spare, budget)?;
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
            budget,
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
                Some(fold.execute(labels.execute(name, tz, &mut admitted)?, &mut admitted, None)?)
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
            .execute(&mut admitted, spec, tf, tz, last_ts, None, None, &mut budget);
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
/// [`TimeFrame::period_start`] of the first raw timestamp, in `tz`. Sub-day
/// labels follow the local grid and longer periods follow the local calendar.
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
    aggregate_bound_period(period, spec, tf, tz, name, budget)
}

fn aggregate_bound_period(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let key = [period_key(period, tf, tz)?];
    let mut scope = budget.scope();
    let positions = row_positions(period.height(), &mut scope)?;
    scope.mark_transient();
    let groups = RowGroups::single(&positions, period.height()).map_err(|(_, error)| error)?;
    let mut mat = MaterializationPlan::new(ROLE, 1);
    let fold = FrameFold::new(&mut mat, period, groups, spec, None, &mut scope)?;
    fold.check()?;
    let labels = GridLabels::new(&mut mat, &key, 1);
    let mut admitted = mat.admit(&mut scope)?;
    let output = fold.execute(labels.execute(name, tz, &mut admitted)?, &mut admitted, None)?;
    admitted.finish();
    drop(positions);
    scope.commit();
    Ok(output)
}

#[cfg(test)]
mod tests;
