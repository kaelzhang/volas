//! Cumulation: group fine bars into coarser periods and aggregate.

use std::borrow::Cow;
use std::mem::size_of;

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, try_push_exact_vec, BudgetArg,
    LeaseBag, MemoryBudget, MemoryReservation,
};
use volas_core::index::SharedIndex;
use volas_core::{
    Buffer, Column, ColumnView, DataFrame, Index, IndexKind, InstantNs, Result, RowGroups, Tz,
    VolasError,
};

use crate::agg::AggSpec;
use crate::error::TimeError;
use crate::fold_plan::{
    checked_add_bytes, checked_array_bytes, defer_overflow, held_name_funded, own_slice_bytes,
    own_slice_funded, row_positions, FrameFold, GridLabels, OpenSpare, RowPositions, ROLE,
};
use crate::forming_bar::{
    validate_empty_append_funded, FormingBar, FormingEdit, FormingState, RunningAggregate,
    RunningAggregatePlan,
};
use crate::time_frame::{period_key, TimeFrame};

/// An incremental OHLCV cumulator. Its forming period owns the fine rows
/// and both running checkpoints.
pub struct Cumulator {
    tf: TimeFrame,
    spec: AggSpec,
    closed: Option<DataFrame>,
    forming: Option<FormingBar>,
}

impl Cumulator {
    /// A fresh cumulator for the given grid and aggregation assignments.
    pub fn new(tf: TimeFrame, spec: AggSpec) -> Self {
        Self {
            tf,
            spec,
            closed: None,
            forming: None,
        }
    }

    /// Ingest an initial batch on the host budget.
    pub fn from_frame(
        fine: &DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
    ) -> std::result::Result<Self, TimeError> {
        let mut budget = MemoryBudget::tracked();
        Self::from_frame_in_budget(fine, tf, spec, &mut budget)
    }

    /// Ingest an initial batch. A representability error in the open period
    /// is reported when its aggregate is requested or the period closes.
    pub fn from_frame_in_budget(
        fine: &DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<Self, TimeError> {
        let budget = budget.ar7_budget();
        spec.check(fine)?;
        cumulation_index(fine)?;
        let mut cumulator = Self::new(tf, spec);
        let (mut closed, state) = if fine.height() == 0 {
            let empty = fine.try_clone_funded(&budget)?;
            let closed = cumulator.spec.empty_aggregate_frame(&empty, &budget)?;
            (Some(closed), FormingState::EmptySeed(empty))
        } else {
            cumulator.stage_grouped(fine, true, &budget)?
        };
        let admitted_spec = cumulator.spec.admitted_on(&budget)?;
        let mut forming = FormingBar::from_admitted(tf, admitted_spec, state);
        forming.admit_and_attach(&budget)?;
        if let Some(closed) = &mut closed {
            closed.admit_on(&budget, ROLE)?;
        }
        cumulator.forming = Some(forming);
        cumulator.closed = closed;
        Ok(cumulator)
    }

    /// Append fine rows as one atomic operation, retaining the trailing period.
    pub fn append(
        &mut self,
        fine: &DataFrame,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<(), TimeError> {
        let budget = budget.ar7_budget();
        let raw = self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed);
        if raw.is_none() {
            self.spec.check(fine)?;
        }
        let (timestamps, fine_tz) = cumulation_index(fine)?;
        if timestamps.is_empty() {
            if let Some(raw) = raw {
                validate_empty_append_funded(raw, fine, &budget)?;
            }
            return Err(VolasError::Value("the data frame to be appended is empty".into()).into());
        }
        let _held = self.admit_existing_on(&budget)?;

        if let Some(forming) = &mut self.forming {
            if let (1, Some(current)) = (timestamps.len(), forming.current_row()) {
                let tz = current.index().tz();
                let key = InstantNs(self.tf.period_start(timestamps[0], &tz)?);
                let closing = if forming.open_key_ns().is_some_and(|open| key > open) {
                    Some(current.try_clone_funded(&budget)?)
                } else {
                    None
                };
                match forming.prepare_funded(
                    FormingEdit::Append {
                        fine,
                        tz: fine_tz,
                        index_name: fine.index().name(),
                    },
                    |_, _| Ok(()),
                    &budget,
                ) {
                    Ok(transition) => {
                        land_closed(&mut self.closed, closing, &budget)?;
                        if let Some(closed) = &mut self.closed {
                            closed.admit_on(&budget, ROLE)?;
                        }
                        transition.land();
                        return Ok(());
                    }
                    Err(TimeError::Core(VolasError::Overflow(_) | VolasError::PrecisionLoss(_))) => {
                    }
                    Err(error) => return Err(error),
                }
            }
        }

        let (closing, state) = self.stage_grouped(fine, false, &budget)?;
        if let Some(forming) = &mut self.forming {
            let mut owners = Vec::new();
            forming.spec().collect_owners(&mut owners)?;
            state.collect_owners(&mut owners)?;
            let staged = LeaseBag::admit_owners(owners, &budget, "forming bar")?;
            let mut next_leases = forming.leases.clone();
            next_leases.replace_for_ledger(budget.ledger_id(), staged)?;
            let transition = forming.transition_with_leases(Some(state), None, false, next_leases);
            land_closed(&mut self.closed, closing, &budget)?;
            if let Some(closed) = &mut self.closed {
                closed.admit_on(&budget, ROLE)?;
            }
            transition.land();
        } else {
            let admitted_spec = self.spec.admitted_on(&budget)?;
            let mut forming = FormingBar::from_admitted(self.tf, admitted_spec, state);
            forming.admit_and_attach(&budget)?;
            land_closed(&mut self.closed, closing, &budget)?;
            if let Some(closed) = &mut self.closed {
                closed.admit_on(&budget, ROLE)?;
            }
            self.forming = Some(forming);
        }
        Ok(())
    }

    fn admit_existing_on(&self, budget: &MemoryBudget) -> Result<LeaseBag> {
        let mut owners = Vec::new();
        if let Some(closed) = &self.closed {
            closed.collect_owners(&mut owners)?;
        }
        if let Some(forming) = &self.forming {
            forming.collect_owners(&mut owners)?;
        }
        LeaseBag::admit_owners(owners, budget, ROLE)
    }

    fn stage_grouped(
        &self,
        fine: &DataFrame,
        materializing: bool,
        budget: &MemoryBudget,
    ) -> Result<(Option<DataFrame>, FormingState)> {
        let raw = match self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed) {
            Some(held) => {
                let mut raw = held.try_clone_funded(budget)?;
                raw.append_in_window_funded(fine, 0, 0, budget)?;
                Cow::Owned(raw)
            }
            None => Cow::Borrowed(fine),
        };
        let (ts, tz) = cumulation_index(&raw)?;
        let runs = PeriodRuns::new(ts, self.tf, tz, budget)?;
        let (closing, bars, aggregate) =
            CumulatePlan::new(&raw, ts, &runs, &self.spec, materializing, budget)?
                .execute(budget, &self.spec, tz)?;
        let key = InstantNs(*runs.keys.last().expect("non-empty cumulation has a period"));
        Ok((closing, FormingState::open(bars, key, aggregate)))
    }

    /// Closed periods plus the current coarse row. The serving budget keeps
    /// the returned storage charged through its last view. Shared capacity
    /// is charged once.
    pub fn frame(&self, budget: &mut impl BudgetArg) -> Result<DataFrame> {
        let budget = budget.ar7_budget();
        let _held = if let Some(closed) = &self.closed {
            let mut owners = Vec::new();
            closed.collect_owners(&mut owners)?;
            LeaseBag::admit_owners(owners, &budget, ROLE)?
        } else {
            LeaseBag::empty()
        };
        let open = self.last_funded(&budget)?;
        match (&self.closed, open) {
            (Some(closed), Some(open)) => concat_snapshot(closed, &open, &budget),
            (Some(closed), None) => closed.try_clone_funded(&budget),
            (None, Some(open)) => Ok(open),
            (None, None) => DataFrame::try_new_funded(Vec::new(), Vec::new(), None, Some(0), &budget),
        }
    }

    /// Consume this cumulator and return its frame and independently owned
    /// forming period on the serving budget.
    pub fn into_parts(
        self,
        budget: &mut impl BudgetArg,
    ) -> Result<(DataFrame, Option<FormingBar>)> {
        let budget = budget.ar7_budget();
        self.into_output(true, &budget)
    }

    /// Consume this cumulator and return its coarse frame.
    pub fn into_frame(self, budget: &mut impl BudgetArg) -> Result<DataFrame> {
        let budget = budget.ar7_budget();
        self.into_output(false, &budget).map(|(frame, _)| frame)
    }

    fn into_output(
        mut self,
        keep_forming: bool,
        budget: &MemoryBudget,
    ) -> Result<(DataFrame, Option<FormingBar>)> {
        let open = self.last_funded(budget)?;
        if !keep_forming {
            self.forming = None;
        }
        let _held = self.admit_existing_on(budget)?;
        land_closed(&mut self.closed, open, budget)?;
        let mut frame = match self.closed {
            Some(frame) => frame,
            None => DataFrame::try_new_funded(Vec::new(), Vec::new(), None, Some(0), budget)?,
        };
        frame.admit_on(budget, ROLE)?;
        if let Some(forming) = &mut self.forming {
            forming.admit_and_attach(budget)?;
        }
        Ok((frame, self.forming))
    }

    /// Return the currently open coarse row, if any. Its backing allocations
    /// stay charged until the last view drops. Shared capacity counts once.
    pub fn last(&self, budget: &mut impl BudgetArg) -> Result<Option<DataFrame>> {
        let budget = budget.ar7_budget();
        self.last_funded(&budget)
    }

    fn last_funded(&self, budget: &MemoryBudget) -> Result<Option<DataFrame>> {
        let Some(forming) = &self.forming else {
            return Ok(None);
        };
        match (forming.current_row(), forming.bars()) {
            (Some(row), _) => Ok(Some(row.try_clone_funded(budget)?)),
            (None, Some(bars)) => Ok(Some(aggregate_bound_period(
                bars,
                &self.spec,
                self.tf,
                &bars.index().tz(),
                bars.index().name(),
                budget,
            )?)),
            (None, None) => Ok(None),
        }
    }

    /// The retained period or raw schema seed.
    pub fn forming_bar(&self) -> Option<&FormingBar> {
        self.forming.as_ref()
    }
}

fn land_closed(
    closed: &mut Option<DataFrame>,
    incoming: Option<DataFrame>,
    budget: &MemoryBudget,
) -> Result<()> {
    if let Some(incoming) = incoming {
        if let Some(target) = closed {
            target.append_new_funded(&incoming, budget)?;
        } else {
            *closed = Some(incoming);
        }
    }
    Ok(())
}

fn cumulation_index(frame: &DataFrame) -> Result<(&[i64], &Tz)> {
    crate::time_frame::require_datetime(
        frame.index(),
        true,
        "cumulation target must have a DatetimeIndex",
    )
}

fn concat_snapshot_col_bytes(c_col: &Column, o_col: &Column, total_rows: usize) -> Result<u128> {
    let payload = match (c_col.view(), o_col.view()) {
        (ColumnView::Str(c_sb, c_val), ColumnView::Str(o_sb, o_val))
            if !c_val.has_nulls() && !o_val.has_nulls() =>
        {
            let off = checked_array_bytes::<i64>(
                total_rows
                    .checked_add(1)
                    .ok_or_else(|| capacity_overflow(ROLE))?,
                ROLE,
            )?;
            let c_off = checked_array_bytes::<i64>(
                c_col.len().checked_add(1).ok_or_else(|| capacity_overflow(ROLE))?,
                ROLE,
            )?;
            let o_off = checked_array_bytes::<i64>(
                o_col.len().checked_add(1).ok_or_else(|| capacity_overflow(ROLE))?,
                ROLE,
            )?;
            let c_data = c_sb.storage_bytes().saturating_sub(c_off);
            let o_data = o_sb.storage_bytes().saturating_sub(o_off);
            checked_add_bytes(off, checked_add_bytes(c_data, o_data, ROLE)?, ROLE)?
        }
        (ColumnView::Str(_, _), _) => {
            let off = checked_array_bytes::<i64>(
                total_rows
                    .checked_add(1)
                    .ok_or_else(|| capacity_overflow(ROLE))?,
                ROLE,
            )?;
            let mut data = 0u128;
            for col in [c_col, o_col] {
                for row in 0..col.len() {
                    if let Some(s) = col.str_at(row) {
                        data = checked_add_bytes(data, s.len() as u128, ROLE)?;
                    }
                }
            }
            checked_add_bytes(off, data, ROLE)?
        }
        (ColumnView::F64(_, _), _) => checked_array_bytes::<f64>(total_rows, ROLE)?,
        (ColumnView::F32(_, _), _) => checked_array_bytes::<f32>(total_rows, ROLE)?,
        (ColumnView::I64(_, _) | ColumnView::Datetime(_, _), _) => {
            checked_array_bytes::<i64>(total_rows, ROLE)?
        }
        (ColumnView::I32(_, _), _) => checked_array_bytes::<i32>(total_rows, ROLE)?,
        (ColumnView::Bool(_, _), _) => checked_array_bytes::<bool>(total_rows, ROLE)?,
    };
    if total_rows > 0 && (c_col.has_missing() || o_col.has_missing()) {
        let words = total_rows.div_ceil(64);
        checked_add_bytes(payload, checked_array_bytes::<u64>(words, ROLE)?, ROLE)
    } else {
        Ok(payload)
    }
}

fn concat_snapshot_bytes(closed: &DataFrame, open: &DataFrame, total_rows: usize) -> Result<u128> {
    let width = closed.width();
    let mut total = checked_array_bytes::<i64>(total_rows, ROLE)?;
    total = checked_add_bytes(total, checked_array_bytes::<Column>(width, ROLE)?, ROLE)?;
    total = checked_add_bytes(total, checked_array_bytes::<String>(width, ROLE)?, ROLE)?;
    for (c_col, o_col) in closed.columns().iter().zip(open.columns()) {
        total = checked_add_bytes(
            total,
            concat_snapshot_col_bytes(c_col, o_col, total_rows)?,
            ROLE,
        )?;
    }
    Ok(total)
}

/// Materialize closed rows and the open row into a single snapshot with
/// exact-capacity value and label buffers.
fn concat_snapshot(
    closed: &DataFrame,
    open: &DataFrame,
    budget: &MemoryBudget,
) -> Result<DataFrame> {
    let total_rows = closed
        .height()
        .checked_add(open.height())
        .ok_or_else(|| capacity_overflow("cumulated frame height"))?;
    let (closed_ts, tz) = cumulation_index(closed)?;
    let (open_ts, _) = cumulation_index(open)?;
    let est = concat_snapshot_bytes(closed, open, total_rows)?;
    let mut preflight = budget.try_reserve(est, ROLE)?;

    let width = closed.width();
    let ts_est = checked_array_bytes::<i64>(total_rows, ROLE)?;
    let col_vec_est = checked_array_bytes::<Column>(width, ROLE)?;
    let name_vec_est = checked_array_bytes::<String>(width, ROLE)?;
    preflight.shrink(ts_est.min(u64::MAX as u128) as u64);
    let mut res = budget.try_reserve(0, ROLE)?;
    let mut ts = try_alloc_exact_vec::<i64>(total_rows, &mut res, ROLE)?;
    ts.extend_from_slice(closed_ts);
    ts.extend_from_slice(open_ts);
    let ts_bytes = (ts.capacity() as u128)
        .saturating_mul(size_of::<i64>() as u128)
        .min(u64::MAX as u128) as u64;
    let ts_res = res.carve_retained(ts_bytes, ROLE)?;
    let ts_buf = Buffer::try_from_vec_with_reservation(ts, ts_res)?;
    let held_name = held_name_funded(closed.index().name(), &mut res, ROLE)?;
    let index = Index::new_funded(None, IndexKind::Datetime(ts_buf, tz.clone()), budget)?
        .with_held_name(held_name)?;
    preflight.shrink(col_vec_est.min(u64::MAX as u128) as u64);
    let mut columns = try_alloc_exact_vec::<Column>(width, &mut res, ROLE)?;
    for (c_col, o_col) in closed.columns().iter().zip(open.columns()) {
        let col_est = concat_snapshot_col_bytes(c_col, o_col, total_rows)?;
        preflight.shrink(col_est.min(u64::MAX as u128) as u64);
        let joined = Column::join_segments_funded(
            &[(c_col, 0, c_col.len()), (o_col, 0, o_col.len())],
            0,
            &mut res,
        )?;
        columns.push(joined);
    }
    let col_bytes = (columns.capacity() as u128)
        .saturating_mul(size_of::<Column>() as u128)
        .min(u64::MAX as u128) as u64;
    let cols_hold = res.carve_retained(col_bytes, ROLE)?.into_hold()?;
    drop(res);

    preflight.shrink(name_vec_est.min(u64::MAX as u128) as u64);
    let mut name_res = budget.try_reserve(0, ROLE)?;
    let mut names = try_alloc_exact_vec::<String>(width, &mut name_res, ROLE)?;
    for name in closed.names() {
        let mut s = try_alloc_exact_string(name.len(), &mut name_res, ROLE)?;
        s.push_str(name);
        names.push(s);
    }
    drop(preflight);
    let shared = SharedIndex::try_new_funded(index)?;
    let mut schema_res = budget.try_reserve(0, ROLE)?;
    let frame = DataFrame::try_from_funded_parts(
        names,
        columns,
        cols_hold,
        shared,
        Some(total_rows),
        &mut schema_res,
        budget,
    )?;
    drop(schema_res);
    drop(name_res);
    Ok(frame)
}

/// One-shot resample of `df` (must have a `DatetimeIndex`) into `tf` periods.
///
/// # Errors
///
/// Returns an error if `df` lacks a `DatetimeIndex`, `spec` is incompatible with `df`,
/// aggregation overflows, or allocation fails.
pub fn cumulate(
    df: &DataFrame,
    tf: TimeFrame,
    spec: &AggSpec,
) -> std::result::Result<DataFrame, TimeError> {
    let mut budget = MemoryBudget::tracked();
    Cumulator::from_frame_in_budget(df, tf, spec.clone(), &mut budget)?
        .into_frame(&mut budget)
        .map_err(Into::into)
}

/// Split a sorted timestamp slice into `[start, end)` runs of the same period
/// (equal [`TimeFrame::period_start`] on `tz`'s local grid).
struct PeriodRuns {
    // Declared BEFORE `_res` so vectors drop strictly before `_res` refunds.
    keys: Vec<i64>,
    starts: Vec<usize>,
    kept: RowPositions,
    _res: MemoryReservation,
}

impl PeriodRuns {
    fn new(ts: &[i64], tf: TimeFrame, tz: &Tz, budget: &MemoryBudget) -> Result<Self> {
        let kept = row_positions(ts.len(), budget)?;
        let mut res = budget.try_reserve(0, "period runs")?;
        let mut keys = Vec::new();
        let mut starts = Vec::new();
        let mut cursor = tf.period_cursor(tz);
        for (i, &stamp) in ts.iter().enumerate() {
            let key = cursor.period_start(stamp)?;
            if keys.last() != Some(&key) {
                try_push_exact_vec(&mut keys, key, &mut res, "period runs")?;
                try_push_exact_vec(&mut starts, i, &mut res, "period runs")?;
            }
        }
        Ok(Self {
            keys,
            starts,
            kept,
            _res: res,
        })
    }

    fn groups(&self, count: usize, raw_height: usize) -> Result<RowGroups<'_>> {
        RowGroups::from_offsets(
            &self.kept.as_slice()[..self.starts[count]],
            &self.starts[..=count],
            raw_height,
        )
        .map_err(|(_, error)| error)
    }
}

struct CumulatePlan<'g, 's> {
    closing: Option<(FrameFold<'g, 's>, GridLabels<'g>)>,
    open_start: usize,
    open_ts: &'s [i64],
    aggregate: RunningAggregatePlan<'g, 's>,
    source: &'s DataFrame,
}

impl<'g, 's> CumulatePlan<'g, 's> {
    fn new(
        raw: &'s DataFrame,
        ts: &'s [i64],
        runs: &'g PeriodRuns,
        spec: &AggSpec,
        materializing: bool,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let closed = runs.keys.len() - 1;
        let start = runs.starts[closed];
        let closing = if closed != 0 {
            let groups = runs.groups(closed, raw.height())?;
            let capacity = if materializing {
                closed
                    .checked_mul(2)
                    .ok_or_else(|| capacity_overflow("closed periods"))?
                    .max(4)
            } else {
                closed
            };
            let labels = GridLabels::new(&runs.keys[..closed], capacity);
            let spare = materializing.then(|| OpenSpare {
                closed_groups: closed,
                rows: closed,
                open: start..raw.height(),
            });
            let fold = FrameFold::new(raw, groups, spec, spare, budget)?;
            fold.check()?;
            Some((fold, labels))
        } else {
            None
        };
        let aggregate = RunningAggregatePlan::new(
            raw,
            &runs.kept.as_slice()[start..],
            runs.keys[closed..].first_chunk::<1>().unwrap(),
            spec,
            budget,
        )?;
        Ok(Self {
            closing,
            open_start: start,
            open_ts: &ts[start..],
            aggregate,
            source: raw,
        })
    }

    fn execute(
        self,
        budget: &MemoryBudget,
        spec: &AggSpec,
        tz: &Tz,
    ) -> Result<(Option<DataFrame>, DataFrame, Option<RunningAggregate>)> {
        let name = self.source.index().name();
        let closing_bytes = match &self.closing {
            Some((fold, labels)) => checked_add_bytes(labels.bytes()?, fold.output_bytes()?, ROLE)?,
            None => 0,
        };
        let open_bytes = own_slice_bytes(
            self.source,
            self.open_start..self.source.height(),
            self.open_ts,
        )?;
        let agg_bytes = self.aggregate.total_bytes(spec)?;
        let total = checked_add_bytes(
            checked_add_bytes(closing_bytes, open_bytes, ROLE)?,
            agg_bytes,
            ROLE,
        )?;
        let mut frame_pf = budget.try_reserve(total, ROLE)?;

        let closing = match self.closing {
            Some((fold, labels)) => {
                let lbl_bytes = labels.bytes()?;
                frame_pf.shrink(lbl_bytes.min(u64::MAX as u128) as u64);
                let index = labels.execute(name, tz, budget)?;
                let parts = fold
                    .execute_parts_funded(budget, Some(&mut frame_pf), None, None)?
                    .map_err(VolasError::from)?;
                Some(parts.into_frame(index, budget)?)
            }
            None => None,
        };

        let open = own_slice_funded(
            self.source,
            self.open_start..self.source.height(),
            self.open_ts,
            name,
            tz,
            Some(&mut frame_pf),
            budget,
        )?;

        let aggregate = defer_overflow(self.aggregate.execute_funded_with_share(
            spec,
            name,
            tz,
            Some(&mut frame_pf),
            None,
            None,
            budget,
        ))?;
        drop(frame_pf);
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
) -> std::result::Result<DataFrame, TimeError> {
    aggregate_period_named(
        period,
        spec,
        tf,
        tz,
        period.index().name(),
        &MemoryBudget::tracked(),
    )
}

pub(crate) fn aggregate_period_named(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &MemoryBudget,
) -> std::result::Result<DataFrame, TimeError> {
    spec.check(period)?;
    aggregate_bound_period(period, spec, tf, tz, name, budget).map_err(Into::into)
}

fn aggregate_bound_period(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &MemoryBudget,
) -> Result<DataFrame> {
    let key = [period_key(period, tf, tz)?.0];
    let positions = row_positions(period.height(), budget)?;
    let groups =
        RowGroups::single(positions.as_slice(), period.height()).map_err(|(_, error)| error)?;
    let fold = FrameFold::new(period, groups, spec, None, budget)?;
    fold.check()?;
    let labels = GridLabels::new(&key, 1);
    let index = labels.execute(name, tz, budget)?;
    let mut output = fold.execute(index, budget, None)?;
    drop(positions);
    output.admit_on(budget, ROLE)?;
    Ok(output)
}

#[cfg(test)]
mod tests;
